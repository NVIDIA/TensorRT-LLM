# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors, HTTP status mappings, and lightweight result types for the trtllm.engine.v1 client."""

from __future__ import annotations

import copyreg
import dataclasses
import ipaddress
import re
import unicodedata
from http import HTTPStatus
from typing import Literal

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

__all__ = [
    "ClientCompletionOutput",
    "ClientLogprob",
    "EngineClientError",
    "EngineProtocolError",
    "EngineRejectionError",
    "EngineRequestError",
    "EngineStartupError",
    "EngineUnavailableError",
    "EngineUnsupportedError",
    "error_code_to_http_status",
    "error_info_to_exception",
    "is_client_fault_error_code",
    "make_completion_output",
    "make_logprob",
    "redact_addresses",
]

_IPV6_ZONE_RE = re.compile(r"^(?:25)?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_IPV6_ZONE_PAT = r"(?:%(?:25)?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)"
_IPV6_LITERAL_PAT = rf"(?=[0-9a-fA-F:.]*:)[0-9a-fA-F:.]+{_IPV6_ZONE_PAT}?"
_IPV_ENTRY_END_PAT = r"(?![0-9A-Za-z_])(?!::)(?!:\d)(?!:[0-9a-fA-F]{1,4}(?![0-9A-Za-z_]))(?!\.\d)"
_UNBRACKETED_IPV6_ENTRY_PAT = (
    rf"(?=[0-9a-fA-F:.]*:)(?:(?:[0-9a-fA-F:.]*[0-9a-fA-F])?::|[0-9a-fA-F.]*:[0-9a-fA-F:.]*[0-9a-fA-F])"
    rf"(?:{_IPV6_ZONE_PAT}(?::\d+)?)?(?!%){_IPV_ENTRY_END_PAT}"
)
_SCHEME_CHAR_CLASS = r"[^\s\"'<>()\[\]{},;]"
_HOST_SUFFIX_GUARD = (
    r"(?!(?<=[.-])(?:ipv4|ipv6|dns|unix|vsock):\d+"
    r"(?![0-9A-Za-z_\[%/]|[-.][0-9A-Za-z_]|::|:\d|:[0-9a-fA-F]{1,4}(?![0-9A-Za-z_])|:[/\[]))"
)
_SCHEME_WORD_STOP = (
    rf"(?!(?<![A-Za-z0-9_]){_HOST_SUFFIX_GUARD}"
    rf"(?-i:ipv4|ipv6|dns|unix-abstract|unix|vsock):{_SCHEME_CHAR_CLASS})"
)
_SCHEME_SUFFIX_CHAR_PAT = rf"{_SCHEME_WORD_STOP}[^\s\"'<>()\[\]{{}},;`:|&?]"
_SCHEME_SUFFIX_CONT_PAT = rf"(?:{_SCHEME_SUFFIX_CHAR_PAT})*"
_SCHEME_SUFFIX_HOST_RE = re.compile(
    r"[.-](?:ipv4|ipv6|dns|unix-abstract|unix|vsock)$",
    flags=re.IGNORECASE,
)
_SHIELD_START = "\ue000"
_SHIELD_END = "\ue001"
_IPV4_ENTRY_PAT = r"(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?"
_IPV6_ENTRY_PAT = (
    rf"(?:\[{_IPV6_LITERAL_PAT}\](?::\d+)?"
    rf"|%5[Bb]{_IPV6_LITERAL_PAT}%5[Dd](?::\d+)?"
    rf"|{_UNBRACKETED_IPV6_ENTRY_PAT})"
)
_IPV4_LIST_MEMBER_PAT = _IPV4_ENTRY_PAT
_IPV6_LIST_MEMBER_PAT = (
    rf"(?:{_IPV6_ENTRY_PAT}|{_IPV4_ENTRY_PAT}"
    rf"|(?=[0-9a-fA-F]{{0,4}}:[0-9a-fA-F]{{0,4}}:){_SCHEME_CHAR_CLASS}+)"
)
_GRPC_SCHEME_URI_RE = re.compile(
    rf"(?:\b{_HOST_SUFFIX_GUARD}ipv4:(?:///)?(?:{_IPV4_ENTRY_PAT}(?:,{_IPV4_LIST_MEMBER_PAT})*|{_SCHEME_CHAR_CLASS}+)"
    rf"|\b{_HOST_SUFFIX_GUARD}ipv6:(?:///)?(?:{_IPV6_ENTRY_PAT}(?:,{_IPV6_LIST_MEMBER_PAT})*|{_SCHEME_CHAR_CLASS}+)"
    rf"|\b{_HOST_SUFFIX_GUARD}dns:(?:{_SCHEME_CHAR_CLASS}|\[{_IPV6_LITERAL_PAT}\])+"
    rf"|\b{_HOST_SUFFIX_GUARD}(?:unix|unix-abstract|vsock):{_SCHEME_CHAR_CLASS}+)"
)
_GRPC_ADDRESS_RE = re.compile(
    rf"(?:{_GRPC_SCHEME_URI_RE.pattern}"
    rf"|(?<!\w)(?:\[\s*{_IPV6_LITERAL_PAT}\s*\]|%5[Bb]{_IPV6_LITERAL_PAT}%5[Dd]):\d+\b"
    rf"|\b(?:\d{{1,3}}\.){{3}}\d{{1,3}}(?:{_IPV6_ZONE_PAT})?:\d+\b)"
)
_IPV4_LIST_TAIL_RE = rf"(?:,{_IPV4_LIST_MEMBER_PAT})*"
_IPV6_LIST_TAIL_RE = rf"(?:,{_IPV6_LIST_MEMBER_PAT})*"
_LOGICAL_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_MAX_IPV6_SCAN_CHARS = 64

# Mapping from trtllm.engine.v1 ErrorCode to native-compatible HTTPStatus.
_ERROR_CODE_HTTP_STATUS: dict[int, HTTPStatus] = {
    pb.common_pb2.ERROR_CODE_UNSPECIFIED: HTTPStatus.INTERNAL_SERVER_ERROR,
    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_UNSUPPORTED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE: HTTPStatus.INTERNAL_SERVER_ERROR,
    pb.common_pb2.ERROR_CODE_OVERLOADED: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_DRAINING: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_LORA_CONFLICT: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_ENGINE_DEAD: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_SLOW_CONSUMER: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_INTERNAL: HTTPStatus.INTERNAL_SERVER_ERROR,
    # Disagg error codes (100..149)
    pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_HANDOFF_INVALID: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_ALREADY_EXISTS: HTTPStatus.CONFLICT,
    pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE: HTTPStatus.INTERNAL_SERVER_ERROR,
    pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT: HTTPStatus.GATEWAY_TIMEOUT,
}

# Codes that map to HTTP 400 (client/request fault).
_CLIENT_FAULT_CODES: frozenset[int] = frozenset(
    {
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED,
        pb.common_pb2.ERROR_CODE_LORA_CONFLICT,
        pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED,
        pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE,
        pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
    }
)


def _is_ascii_word_char(ch: str) -> bool:
    """Return True if ``ch`` is an ASCII letter or digit."""
    return ch.isascii() and ch.isalnum()


def _sub_outside_placeholders(pattern: re.Pattern[str], replacement: str, text: str) -> str:
    """Apply ``pattern.sub`` only to segments outside existing ``<engine>`` placeholders."""
    if "<engine>" not in text:
        return pattern.sub(replacement, text)
    return "<engine>".join(pattern.sub(replacement, part) for part in text.split("<engine>"))


def _make_shield_token(text: str, index: int) -> str:
    """Create a collision-free temporary placeholder accepted by ``_SCHEME_CHAR_CLASS``."""
    pad = ""
    while True:
        tok = f"{_SHIELD_START}{pad}{index}{_SHIELD_END}"
        if tok not in text:
            return tok
        pad += "x"


def _sub_grpc_addresses(text: str) -> str:
    """Apply ``_GRPC_ADDRESS_RE`` while expanding IPv4:port matches inside valid IPv4-mapped IPv6."""
    matches = list(_GRPC_ADDRESS_RE.finditer(text))
    if not matches:
        return text
    out: list[str] = []
    cursor = 0
    for m in matches:
        start, end = m.span()
        if start < cursor:
            continue
        matched = m.group(0)
        # If this is a bare IPv4[zone]:port match immediately preceded by ":", check whether a
        # preceding colon-delimited IPv6 prefix forms a valid IPv4-embedded IPv6 literal
        # (e.g. "::ffff:10.0.0.1:50051", "0:0:0:0:0:ffff:10.0.0.1:50051",
        # "64:ff9b::10.0.0.1:50051", "::0:0:0:0:ffff:10.0.0.1:50051",
        # "peer:::ffff:10.0.0.1:50051", "::ffff:10.0.0.1%eth0:50051") and replace the full literal.
        if start > cursor and matched[0].isdigit() and text[start - 1] == ":":
            ipv4_host = matched.rpartition(":")[0]
            scan_start = max(cursor, start - _MAX_IPV6_SCAN_CHARS)
            i = start - 1
            while i > scan_start and (
                (text[i - 1].isascii() and text[i - 1].isalnum()) or text[i - 1] in "_-:"
            ):
                i -= 1
            prefix = text[i:start]
            expanded_start: int | None = None
            # Try candidate starts (longest valid IPv6 prefix first) that begin at an IPv6
            # token boundary (either start of prefix or right after a colon delimiter).
            candidate_offsets = [0]
            pos = prefix.find(":")
            while pos != -1:
                if pos + 1 < len(prefix):
                    candidate_offsets.append(pos + 1)
                pos = prefix.find(":", pos + 1)
            for off in candidate_offsets:
                cand_prefix = prefix[off:]
                if not cand_prefix:
                    continue
                abs_start = i + off
                # Do not start an IPv4-embedded IPv6 prefix in the middle of a longer hex/colon
                # chain (e.g. "1:2:3:4:5:6::7:8:9:a:10.0.0.1:50051"): only accept a prefix after
                # a non-IPv6 label boundary (e.g. "peer:", "backend:") or start of token.
                if off > 0:
                    before_colon = prefix[: off - 1]
                    last_seg = before_colon.rsplit(":", 1)[-1]
                    if (
                        last_seg
                        and len(last_seg) <= 4
                        and all(ch in "0123456789abcdefABCDEF" for ch in last_seg)
                    ):
                        continue
                # Do not swallow a leading ASCII/non-ASCII word directly glued to "::"
                # (e.g. "bad::10.0.0.1:50051" or "模块::10.0.0.1:50051"), unless the prefix
                # starts after a colon or non-word character (e.g. "peer:::ffff:10.0.0.1:50051").
                if cand_prefix.startswith("::") and abs_start > cursor:
                    prev_ch = text[abs_start - 1]
                    if prev_ch.isalnum() or prev_ch in "_-":
                        continue
                if _is_valid_ipv6_literal(f"{cand_prefix}{ipv4_host}"):
                    expanded_start = abs_start
                    break
            if expanded_start is not None:
                start = expanded_start
        out.append(text[cursor:start])
        out.append("<engine>")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _extract_target_fqdns(target: str) -> set[str]:
    """Return lower-cased dotted FQDN hostnames (containing ``.``) present in ``target``."""
    if not target:
        return set()
    raw_tokens: list[str] = []
    if target.startswith("dns://"):
        rest = target[len("dns://") :]
        authority, slash, path_target = rest.partition("/")
        if authority:
            raw_tokens.append(authority)
        if slash and path_target:
            raw_tokens.append(path_target)
    elif target.startswith("dns:"):
        raw_tokens.append(target[len("dns:") :].lstrip("/"))
    elif target.startswith("unix://") and not target.startswith("unix:///"):
        authority = target[len("unix://") :].partition("/")[0]
        if authority:
            raw_tokens.append(authority)
    elif not target.startswith(("unix:", "unix-abstract:", "ipv4:", "ipv6:", "vsock:")):
        raw_tokens.append(target)

    fqdns: set[str] = set()
    for tok in raw_tokens:
        if not tok or tok.startswith("[") or tok.lower().startswith("%5b"):
            continue
        host, sep, port = tok.rpartition(":")
        candidate = host if (sep and port.isdigit()) else tok
        if (
            candidate
            and "." in candidate
            and ":" not in candidate
            and _LOGICAL_FIELD_RE.fullmatch(candidate)
        ):
            fqdns.add(candidate.lower())
    return fqdns


def _contains_dotted_segment_seq(field_name: str, fqdn: str) -> bool:
    """Return True if dot-delimited ``fqdn`` appears as contiguous dot segments in ``field_name``."""
    field_parts = field_name.lower().split(".")
    fqdn_parts = fqdn.split(".")
    n = len(fqdn_parts)
    if n == 0 or n > len(field_parts):
        return False
    return any(field_parts[idx : idx + n] == fqdn_parts for idx in range(len(field_parts) - n + 1))


def _is_valid_ipv6_literal(text: str) -> bool:
    """Return True if ``text`` is a valid bare IPv6 literal with an optional RFC 6874 zone."""
    base, sep, zone = text.partition("%")
    if sep and not _IPV6_ZONE_RE.fullmatch(zone):
        return False
    try:
        ipaddress.IPv6Address(base)
        return True
    except ValueError:
        return False


def _append_ipv6_variants(
    raw_host: str,
    exact_variants: list[str],
    ipv6_variants: list[str],
    ipv6_strict_variants: list[str],
) -> None:
    stripped_host = (
        raw_host[1:-1].strip() if raw_host.startswith("[") and raw_host.endswith("]") else raw_host
    )
    if not stripped_host:
        return
    if raw_host.startswith("[") and raw_host.endswith("]"):
        exact_variants.append(raw_host)
    if ":" not in stripped_host:
        return
    exact_variants.append(f"[{stripped_host}]")
    exact_variants.append(f"%5B{stripped_host}%5D")
    base_v6, sep_pct, zone = stripped_host.partition("%")
    if sep_pct and base_v6:
        # The configured endpoint specifies an explicit zone: keep the zone-stripped bare host
        # strict (do not swallow a different zone like "%enp0s3" or "%eth0.vlan1") while matching
        # both raw "%zone" and RFC 6874 "%25zone" spellings.
        ipv6_strict_variants.append(stripped_host)
        ipv6_strict_variants.append(base_v6)
        exact_variants.append(f"[{base_v6}]")
        exact_variants.append(f"%5B{base_v6}%5D")
        if zone.startswith("25") and len(zone) > 2:
            raw_zone_host = f"{base_v6}%{zone[2:]}"
            ipv6_strict_variants.append(raw_zone_host)
            exact_variants.append(f"[{raw_zone_host}]")
            exact_variants.append(f"%5B{raw_zone_host}%5D")
        elif zone:
            enc_zone_host = f"{base_v6}%25{zone}"
            ipv6_strict_variants.append(enc_zone_host)
            exact_variants.append(f"[{enc_zone_host}]")
            exact_variants.append(f"%5B{enc_zone_host}%5D")
    else:
        ipv6_variants.append(stripped_host)


def _normalize_percent_brackets(token: str) -> str:
    """Normalize percent-encoded ``%5B...%5D`` IPv6 bracket tokens to ``[...]``."""
    lower = token.lower()
    if lower.startswith("%5b"):
        end_idx = lower.find("%5d", 3)
        if end_idx != -1:
            return f"[{token[3:end_idx]}]{token[end_idx + 3 :]}"
    return token


def _append_host_variants(
    host_port: str,
    exact_variants: list[str],
    anchored_variants: list[str],
    ipv6_variants: list[str],
    ipv6_strict_variants: list[str],
    ipv6_port_variants: list[str],
) -> None:
    if not host_port or host_port.startswith("/") or "://" in host_port:
        return
    host_port = _normalize_percent_brackets(host_port)
    if host_port.startswith("[") and host_port.endswith("]"):
        _append_ipv6_variants(host_port, exact_variants, ipv6_variants, ipv6_strict_variants)
        return
    host_part, sep, port_part = host_port.rpartition(":")
    if not (sep and host_part and port_part.isdigit()):
        return
    if host_part.startswith("[") and host_part.endswith("]"):
        prev_v6 = len(ipv6_variants)
        prev_strict = len(ipv6_strict_variants)
        _append_ipv6_variants(host_part, exact_variants, ipv6_variants, ipv6_strict_variants)
        for v6_host in ipv6_variants[prev_v6:] + ipv6_strict_variants[prev_strict:]:
            ipv6_port_variants.append(f"{v6_host}:{port_part}")
        return
    if ":" in host_part:
        if _is_valid_ipv6_literal(host_port):
            _append_ipv6_variants(host_port, exact_variants, ipv6_variants, ipv6_strict_variants)
        return
    if len(host_part) >= 4:
        anchored_variants.append(host_part)


def _add_endpoint_token(
    token: str,
    exact_variants: list[str],
    anchored_variants: list[str],
    ipv6_variants: list[str],
    ipv6_strict_variants: list[str],
) -> None:
    """Classify a parsed host[:port] or path fragment as exact, word-anchored, or bare IPv6."""
    if not token:
        return
    if token.startswith("/"):
        exact_variants.append(token)
        return
    normalized = _normalize_percent_brackets(token)
    if normalized != token:
        exact_variants.append(token)
    if normalized.startswith("[") and normalized.endswith("]"):
        _append_ipv6_variants(normalized, exact_variants, ipv6_variants, ipv6_strict_variants)
        return
    host_part, sep, port_part = normalized.rpartition(":")
    if sep and host_part and port_part.isdigit():
        if host_part.startswith("[") and host_part.endswith("]"):
            exact_variants.append(normalized)
            return
        if ":" not in host_part:
            exact_variants.append(normalized)
            return
    if ":" in normalized and _is_valid_ipv6_literal(normalized):
        _append_ipv6_variants(normalized, exact_variants, ipv6_variants, ipv6_strict_variants)
        return
    if len(normalized) >= 4:
        anchored_variants.append(normalized)


def _redact_ipv6_variant(
    text: str,
    variant: str,
    *,
    has_port: bool = False,
    allow_zone_suffix: bool = True,
) -> str:
    """Redact a bare IPv6 literal (optionally with an attached zone or port) on IPv6 boundaries.

    Preserves adjacent non-hex words (e.g. ``ns::1``, ``::1ms``, ``fe80::1%enp0s3``) and
    longer IPv6 addresses sharing a prefix/suffix (e.g. ``fe80::1``, ``::1:2``, ``2001:db8::1``,
    ``fe80::1:2.50051``, ``fd00::1.2.3.4``), while still redacting addresses preceded by
    non-IPv6 labels (e.g. ``backend:fd00::1``, ``backend::fd00::1``, ``node1:fd00::1``) or
    followed by a zone (``fd00::1%eth0``), punctuation (``fd00::1: refused``, ``fd00::1.``),
    or ``addr.port`` notation (``fd00::1.50051``).
    """
    has_zone = "%" in variant
    has_hex_digit = any(ch in "0123456789abcdefABCDEF" for ch in variant)
    word_char = _is_ascii_word_char if has_hex_digit else str.isalnum
    if has_port:
        host_part, _, port_part = variant.rpartition(":")
        if not has_zone and allow_zone_suffix:
            pattern = re.compile(
                rf"{re.escape(host_part)}{_IPV6_ZONE_PAT}?:{re.escape(port_part)}",
                flags=re.IGNORECASE,
            )
        else:
            pattern = re.compile(re.escape(variant), flags=re.IGNORECASE)
    elif has_zone or not allow_zone_suffix:
        pattern = re.compile(re.escape(variant), flags=re.IGNORECASE)
    else:
        # An unzoned bare IPv6 host followed by an RFC 6874 zone (e.g. "fd00::1%eth0") still
        # exposes the configured host; match the optional zone so the full host+zone is redacted.
        pattern = re.compile(
            rf"{re.escape(variant)}{_IPV6_ZONE_PAT}?",
            flags=re.IGNORECASE,
        )

    def _replace(match: re.Match[str]) -> str:
        start, end = match.span()
        matched_text = match.group(0)
        matched_has_zone = has_zone or ("%" in matched_text)
        if start > 0 and (word_char(text[start - 1]) or text[start - 1] in "_-"):
            return matched_text
        if end < len(text) and (word_char(text[end]) or text[end] in "_%-"):
            return matched_text
        if end < len(text):
            nxt = text[end]
            if nxt == ":" and not matched_has_zone:
                if not has_port or _is_valid_ipv6_literal(matched_text):
                    if end + 1 < len(text) and text[end + 1] == ":":
                        return matched_text
                    j = end + 1
                    j_limit = min(len(text), end + _MAX_IPV6_SCAN_CHARS)
                    while j < j_limit and (_is_ascii_word_char(text[j]) or text[j] in "_-:."):
                        j += 1
                    ext = text[start:j].rstrip(":.")
                    if len(ext) > end - start:
                        if _is_valid_ipv6_literal(ext):
                            return matched_text
                        # Check colon- and dot-delimited prefixes of `ext` so a longer IPv6
                        # address before a diagnostic or addr.port suffix (e.g.
                        # "fe80::1:2:refused", "fe80::1:2.50051") is preserved.
                        tail_rel = ext[end - start :]
                        for sep in ":.":
                            sep_pos = tail_rel.find(sep, 1)
                            while sep_pos != -1:
                                cand = ext[: (end - start) + sep_pos].rstrip(".")
                                if len(cand) > end - start and _is_valid_ipv6_literal(cand):
                                    return matched_text
                                sep_pos = tail_rel.find(sep, sep_pos + 1)
            elif nxt == "." and end + 1 < len(text):
                if matched_has_zone and not has_port:
                    if _is_ascii_word_char(text[end + 1]) or text[end + 1] in "_-":
                        return matched_text
                elif text[end + 1] in "0123456789":
                    j = end + 1
                    j_limit = min(len(text), end + _MAX_IPV6_SCAN_CHARS)
                    while j < j_limit and text[j] in "0123456789.":
                        j += 1
                    run = text[start:j].rstrip(".")
                    k = len(run)
                    while k > end - start:
                        if _is_valid_ipv6_literal(run[:k]):
                            return matched_text
                        k = run.rfind(".", end - start + 1, k)
        if start > 0 and text[start - 1] == ":":
            i = start - 1
            i_limit = max(0, start - _MAX_IPV6_SCAN_CHARS)
            while i > i_limit and (
                text[i - 1].isalnum()
                or unicodedata.category(text[i - 1]).startswith("M")
                or text[i - 1] in "_-:.\u200c\u200d"
            ):
                i -= 1
            # Combining marks and ZWJ/ZWNJ belong to a word only after a letter or digit (not emoji).
            while i < start - 1 and not (text[i].isalnum() or text[i] in "_-:."):
                i += 1
            prefix = text[i : start - 1]
            # An ASCII run glued directly to a non-ASCII word is part of that non-ASCII label
            # unless it contains ":" (an explicit multi-group IPv6 prefix such as
            # "连接2001:0:db8::1失败"), while non-ASCII labels like "错误码1234:fd00::1" or
            # "त्रुटि1:fd00::1" remain recognized as labels rather than IPv6 groups.
            ascii_prefix = prefix
            if prefix and not prefix.isascii():
                last_non_ascii = max(idx for idx, ch in enumerate(prefix) if not ch.isascii())
                tail_after_non_ascii = prefix[last_non_ascii + 1 :]
                ascii_prefix = (
                    tail_after_non_ascii.lstrip(":") if ":" in tail_after_non_ascii else ""
                )
            check_body = matched_text.rpartition(":")[0] if has_port else matched_text
            if start >= 2 and text[start - 2] == ":":
                # Two preceding colons may be part of a larger IPv6 literal (e.g. "fe80::1" for
                # variant "::1"), OR a non-IPv6 C++/log label delimiter like "backend::fd00::1".
                # Reject only when a valid larger IPv6 literal includes "::".
                if _is_valid_ipv6_literal(f"::{check_body}"):
                    return matched_text
                if ascii_prefix and _is_valid_ipv6_literal(f"{ascii_prefix}:{check_body}"):
                    return matched_text
                if ":" in ascii_prefix:
                    sep_pos = ascii_prefix.find(":")
                    while sep_pos != -1:
                        suffix = ascii_prefix[sep_pos + 1 :]
                        if suffix and _is_valid_ipv6_literal(f"{suffix}:{check_body}"):
                            return matched_text
                        sep_pos = ascii_prefix.find(":", sep_pos + 1)
            elif ascii_prefix:
                # Inspect the full prefix first; if an outer non-IPv6 label precedes a real
                # IPv6 prefix (e.g. "peer:2001:db8::1"), test colon-delimited suffixes of the
                # prefix as well so "db8::1" does not corrupt "2001:db8::1".
                if _is_valid_ipv6_literal(f"{ascii_prefix}:{check_body}"):
                    return matched_text
                if ":" in ascii_prefix:
                    sep_pos = ascii_prefix.find(":")
                    while sep_pos != -1:
                        suffix = ascii_prefix[sep_pos + 1 :]
                        if suffix and _is_valid_ipv6_literal(f"{suffix}:{check_body}"):
                            return matched_text
                        sep_pos = ascii_prefix.find(":", sep_pos + 1)
        return "<engine>"

    return pattern.sub(_replace, text)


def redact_addresses(text: str, target: str = "") -> str:
    """Replace engine endpoint, bare UDS/host forms, and gRPC peer addresses with '<engine>'.

    Matching boundaries and intentional trade-offs:
    - For a target with a scheme or a port, DNS hostnames shorter than 4 characters are masked
      only with their port or scheme (e.g. ``gw:50051``, ``dns:///gw:50051``), and relative or
      abstract socket names shorter than 4 characters only in their ``unix:`` / ``unix-abstract:``
      forms; the bare name (``gw``, ``@gw``) is left unchanged so short prose words are not
      corrupted. IP literals such as ``::1`` are masked at any length.
    - Bare IPv6 variants preserve longer valid IPv6 addresses sharing a prefix or suffix: hex
      groups of 1–4 digits and a colon before the host (e.g. ``dead:fd00::1``, ``2001:db8::1``),
      or ``:`` and hex groups after it (e.g. ``fd00::1:dead``, ``fd00::1:9000``), keep the match
      only when together they form a longer valid IPv6 literal (an ASCII run glued directly to a
      non-ASCII word counts as part of that label unless it contains ``:``, e.g.
      ``错误码1234:fd00::1`` masks the host while ``连接2001:0:db8::1失败`` and ``连接：2001:db8::1失败``
      keep the longer address), while ``::`` or a ``%`` that does not start an expected zone right
      after the host preserve it. For explicitly zoned targets,
      zoned ``addr%zone.port`` strings (e.g. ``fe80::1%eth0.50051``) are likewise preserved
      because a numeric dotted tail cannot be distinguished from a VLAN zone such as ``eth0.100``.
    """
    if target:
        exact_variants: list[str] = []
        anchored_variants: list[str] = []
        ipv6_variants: list[str] = []
        ipv6_strict_variants: list[str] = []
        ipv6_port_variants: list[str] = []
        pre_regex_exact_targets: list[str] = []
        pre_regex_exact_paths: list[str] = []
        is_scheme_target = target.startswith(
            ("unix:", "unix-abstract:", "dns:", "ipv4:", "ipv6:", "vsock:")
        )
        is_bare_ipv6_target = not is_scheme_target and _is_valid_ipv6_literal(target)
        if is_bare_ipv6_target:
            _append_ipv6_variants(target, exact_variants, ipv6_variants, ipv6_strict_variants)
        else:
            exact_variants.append(target)

        if target.startswith("unix:///"):
            uds_path = target[len("unix://") :]
            if len(uds_path) > 1:
                exact_variants.append(uds_path)
                pre_regex_exact_paths.append(uds_path)
                pre_regex_exact_targets.append(f"unix:{uds_path}")
        elif target.startswith("unix://"):
            rest = target[len("unix://") :]
            authority, slash, path_rest = rest.partition("/")
            if authority:
                _add_endpoint_token(
                    authority,
                    exact_variants,
                    anchored_variants,
                    ipv6_variants,
                    ipv6_strict_variants,
                )
            if slash and path_rest:
                uds_path = f"/{path_rest}"
                exact_variants.append(uds_path)
                pre_regex_exact_paths.append(uds_path)
                pre_regex_exact_targets.append(f"unix://{uds_path}")
                pre_regex_exact_targets.append(f"unix:{uds_path}")
        elif target.startswith("unix:"):
            uds_rest = target[len("unix:") :]
            if uds_rest.startswith("/"):
                if len(uds_rest) > 1:
                    exact_variants.append(uds_rest)
                    pre_regex_exact_paths.append(uds_rest)
                    pre_regex_exact_targets.append(f"unix://{uds_rest}")
            elif len(uds_rest) >= 4:
                anchored_variants.append(uds_rest)
        elif target.startswith("unix-abstract:"):
            abstract_name = target[len("unix-abstract:") :]
            if len(abstract_name) >= 4:
                anchored_variants.append(abstract_name)
        elif target.startswith("dns://"):
            # RFC/gRPC dns target: dns://[authority]/host[:port]
            rest = target[len("dns://") :]
            authority, slash, path_target = rest.partition("/")
            if authority:
                _add_endpoint_token(
                    authority,
                    exact_variants,
                    anchored_variants,
                    ipv6_variants,
                    ipv6_strict_variants,
                )
            if slash and path_target:
                _add_endpoint_token(
                    path_target,
                    exact_variants,
                    anchored_variants,
                    ipv6_variants,
                    ipv6_strict_variants,
                )
        elif target.startswith("dns:"):
            _add_endpoint_token(
                target[len("dns:") :].lstrip("/"),
                exact_variants,
                anchored_variants,
                ipv6_variants,
                ipv6_strict_variants,
            )
        elif target.startswith(("ipv4:", "ipv6:")):
            addr_list = target.split(":", 1)[1].lstrip("/")
            if addr_list:
                if "," in addr_list:
                    exact_variants.append(addr_list)
                for item in addr_list.split(","):
                    _add_endpoint_token(
                        item.strip(),
                        exact_variants,
                        anchored_variants,
                        ipv6_variants,
                        ipv6_strict_variants,
                    )

        # Preserve exact scheme-prefixed targets (including comma-separated ipv4:/ipv6: tails
        # and alternate absolute unix:/// vs unix:/ spellings, e.g. paths with parentheses) and
        # exact bare absolute UDS socket paths (not preceded by a unix: URI prefix) before generic
        # regex redaction, then run _GRPC_ADDRESS_RE before bare host:port / host variants so forms
        # like "ipv4:10.0.0.1:9000" are replaced as a single unit when target is "10.0.0.1:9000".
        if is_scheme_target:
            scheme_pat = re.escape(target)
            if target.startswith("ipv4:"):
                scheme_pat += _IPV4_LIST_TAIL_RE + _IPV_ENTRY_END_PAT + r"(?!:\d|[-.][0-9A-Za-z_])"
            elif target.startswith("ipv6:"):
                if "]" not in target and "%5d" not in target.lower() and "%" not in target:
                    scheme_pat += rf"(?:{_IPV6_ZONE_PAT}(?::\d+)?)?"
                scheme_pat += _IPV6_LIST_TAIL_RE + _IPV_ENTRY_END_PAT + r"(?!:\d|[-.][0-9A-Za-z_])"
            elif target.startswith("dns:"):
                scheme_pat += rf"(?:{_SCHEME_SUFFIX_CHAR_PAT}|\[{_IPV6_LITERAL_PAT}\]|:\d+)*"
            else:
                scheme_pat += _SCHEME_SUFFIX_CONT_PAT
            text = re.sub(scheme_pat, "<engine>", text, flags=re.IGNORECASE)
        for alt_target in sorted(set(pre_regex_exact_targets), key=len, reverse=True):
            text = re.sub(
                rf"{re.escape(alt_target)}{_SCHEME_SUFFIX_CONT_PAT}",
                "<engine>",
                text,
                flags=re.IGNORECASE,
            )
        for uds_path in sorted(set(pre_regex_exact_paths), key=len, reverse=True):
            text = re.sub(
                rf"(?<!unix:)(?<!unix://){re.escape(uds_path)}",
                "<engine>",
                text,
                flags=re.IGNORECASE,
            )
        # Temporarily shield configured hostnames ending in a gRPC scheme word (e.g.
        # "gpu-node-ipv6:50051", "dns:///gpu-node-dns:50051", "gpu-node-unix-abstract:50051")
        # while _sub_grpc_addresses runs: shield tokens match _SCHEME_CHAR_CLASS so enclosing
        # gRPC URIs (e.g. "dns:///gpu-node-ipv6:50051" or "unix:/.../gpu-node-ipv6:50051.sock")
        # still collapse to a single "<engine>", while other ports/suffixes (e.g.
        # "http://gpu-node-ipv6:8000/metrics", "gpu-node-ipv6:50051.bak") cannot split the host.
        shielded: dict[str, str] = {}
        scheme_hp_pairs: list[tuple[str, str]] = []
        for candidate_hp in sorted(set(exact_variants), key=len, reverse=True):
            if candidate_hp.startswith("/") or "://" in candidate_hp:
                continue
            hp_host, hp_sep, hp_port = candidate_hp.rpartition(":")
            if (
                hp_sep
                and hp_port.isdigit()
                and ":" not in hp_host
                and _SCHEME_SUFFIX_HOST_RE.search(hp_host)
            ):
                scheme_hp_pairs.append((candidate_hp, hp_host))
        for candidate_hp, hp_host in scheme_hp_pairs:
            host_key = hp_host.lower()
            token = shielded.get(host_key)
            if token is None:
                token = _make_shield_token(text, len(shielded))
                shielded[host_key] = token
            text = _sub_outside_placeholders(
                re.compile(
                    rf"(?<![A-Za-z0-9_.-]){re.escape(candidate_hp)}(?![0-9])",
                    flags=re.IGNORECASE,
                ),
                token,
                text,
            )
        bare_scheme_hosts = list(anchored_variants)
        if (
            not is_scheme_target
            and not is_bare_ipv6_target
            and ":" not in target
            and not target.startswith("/")
            and _SCHEME_SUFFIX_HOST_RE.search(target)
        ):
            bare_scheme_hosts.append(target)
        for hp_host in sorted(set(bare_scheme_hosts), key=len, reverse=True):
            if ":" not in hp_host and _SCHEME_SUFFIX_HOST_RE.search(hp_host):
                host_key = hp_host.lower()
                if host_key not in shielded:
                    shielded[host_key] = _make_shield_token(text, len(shielded))
        for host_key, token in sorted(shielded.items(), key=lambda kv: len(kv[0]), reverse=True):
            # Do not shield a bare scheme-suffixed host when followed by ":" and a non-port
            # gRPC URI payload (e.g. "peer-unix:/workspace/peer.sock", "peer-dns:///kv:8001",
            # "kv-vsock:3:50051"), while still shielding HTTP/gRPC ports like ":8000/metrics".
            text = _sub_outside_placeholders(
                re.compile(
                    rf"(?<![A-Za-z0-9_.-]){re.escape(host_key)}"
                    rf"(?![A-Za-z0-9_-])(?!:(?:/|\[|[0-9a-fA-F:.]*:|\d+:\d+))",
                    flags=re.IGNORECASE,
                ),
                token,
                text,
            )
        text = _sub_grpc_addresses(text)
        if shielded:
            unshield_re = re.compile("|".join(re.escape(tok) for tok in shielded.values()))
            text = unshield_re.sub("<engine>", text)
        if not is_bare_ipv6_target and not is_scheme_target:
            text = _sub_outside_placeholders(
                re.compile(re.escape(target), flags=re.IGNORECASE),
                "<engine>",
                text,
            )

        for v in list(exact_variants):
            _append_host_variants(
                v,
                exact_variants,
                anchored_variants,
                ipv6_variants,
                ipv6_strict_variants,
                ipv6_port_variants,
            )

        # Pair each variant with its matching mode: "exact" (absolute path / host:port / [ipv6]),
        # "word" (bare hostnames and relative/abstract UDS names), "ipv6" (unzoned bare IPv6
        # literals that also redact an attached zone), "ipv6_strict" (explicit-zone IPv6 literals
        # and their zone-stripped base), or "ipv6_port" / "ipv6_port_strict" (bare IPv6 host +
        # configured port).
        strict_host_set = set(ipv6_strict_variants)
        candidates: dict[
            str, Literal["exact", "word", "ipv6", "ipv6_strict", "ipv6_port", "ipv6_port_strict"]
        ] = {}
        for variant in exact_variants:
            if variant and (is_bare_ipv6_target or variant != target):
                candidates[variant] = "exact"
        for ipv6_port in ipv6_port_variants:
            if ipv6_port and ipv6_port not in candidates:
                port_host = ipv6_port.rpartition(":")[0]
                candidates[ipv6_port] = (
                    "ipv6_port_strict" if port_host in strict_host_set else "ipv6_port"
                )
        for ipv6_host in ipv6_variants:
            if ipv6_host and ipv6_host not in candidates:
                candidates[ipv6_host] = "ipv6"
        for ipv6_strict in ipv6_strict_variants:
            if ipv6_strict and ipv6_strict not in candidates:
                candidates[ipv6_strict] = "ipv6_strict"
        for host in anchored_variants:
            if host and host not in candidates:
                candidates[host] = "word"

        for variant, mode in sorted(candidates.items(), key=lambda kv: len(kv[0]), reverse=True):
            if mode == "ipv6":
                text = _sub_outside_placeholders(
                    re.compile(
                        rf"(?:\[\s*{re.escape(variant)}{_IPV6_ZONE_PAT}?\s*\]|%5[Bb]{re.escape(variant)}{_IPV6_ZONE_PAT}?%5[Dd])",
                        flags=re.IGNORECASE,
                    ),
                    "<engine>",
                    text,
                )
                text = _redact_ipv6_variant(text, variant)
            elif mode == "ipv6_strict":
                text = _redact_ipv6_variant(text, variant, allow_zone_suffix=False)
            elif mode == "ipv6_port":
                text = _redact_ipv6_variant(text, variant, has_port=True)
            elif mode == "ipv6_port_strict":
                text = _redact_ipv6_variant(text, variant, has_port=True, allow_zone_suffix=False)
            elif mode == "word":
                escaped = re.escape(variant)
                text = _sub_outside_placeholders(
                    re.compile(
                        f"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])",
                        flags=re.IGNORECASE,
                    ),
                    "<engine>",
                    text,
                )
            else:
                text = _sub_outside_placeholders(
                    re.compile(re.escape(variant), flags=re.IGNORECASE),
                    "<engine>",
                    text,
                )
        return text
    return _sub_grpc_addresses(text)


def error_code_to_http_status(code: int) -> HTTPStatus:
    """Map trtllm.engine.v1.ErrorCode integer to HTTPStatus."""
    return _ERROR_CODE_HTTP_STATUS.get(int(code), HTTPStatus.INTERNAL_SERVER_ERROR)


def is_client_fault_error_code(code: int) -> bool:
    """Return True if ErrorCode represents a 400 Bad Request client error."""
    return int(code) in _CLIENT_FAULT_CODES


try:
    from tensorrt_llm.executor.utils import RequestError as _BaseRequestError
except (ImportError, ModuleNotFoundError):
    _BaseRequestError = RuntimeError


class EngineClientError(RuntimeError):
    """Base error for all trtllm.engine.v1 client errors."""


class EngineStartupError(EngineClientError):
    """Startup handshake, readiness, or tokenizer fingerprint check failed."""

    def __init__(self, message: str, *, fatal: bool = True) -> None:
        self.fatal = bool(fatal)
        super().__init__(message)


class EngineProtocolError(EngineClientError):
    """The remote engine violated the trtllm.engine.v1 wire protocol."""


class EngineUnsupportedError(NotImplementedError):
    """An endpoint or feature is not supported on the trtllm.engine.v1 client path (HTTP 501)."""


class EngineRequestError(EngineClientError, _BaseRequestError):
    """Typed per-request error from SubmitAck.rejected, Frame ERROR row, or synthesized stream loss.

    Carries the full trtllm.engine.v1 ErrorInfo fields plus the mapped HTTPStatus.
    Inherits from ``RequestError`` when available so OpenAI/Anthropic/Responses
    stream classifiers recognize engine-side rejections natively.
    """

    def __init__(
        self,
        code: int,
        message: str,
        *,
        retry_scope: int = pb.common_pb2.RETRY_SCOPE_NONE,
        field: str | None = None,
        engine_fatal: bool = False,
        http_status: HTTPStatus | None = None,
    ) -> None:
        self.code = int(code)
        self.retry_scope = int(retry_scope)
        self.field = field
        self.engine_message = message
        self.engine_fatal = bool(engine_fatal)
        self.http_status = (
            http_status if http_status is not None else error_code_to_http_status(code)
        )
        try:
            code_name = pb.common_pb2.ErrorCode.Name(self.code)
        except ValueError:
            code_name = str(self.code)
        self.code_name = code_name
        prefix = f"[{code_name}]"
        if field:
            prefix = f"[{code_name} field={field}]"
        super().__init__(f"{prefix} {message}" if message else prefix)

    def __reduce__(self) -> tuple[object, ...]:
        # Rebuild without __init__: ``args`` already holds the formatted message, and
        # ``__dict__`` holds the structured fields that BaseException.__setstate__ restores.
        return (copyreg.__newobj__, (type(self), *self.args), self.__dict__.copy())

    @property
    def status_code(self) -> HTTPStatus:
        """HTTPStatus alias for serving error adaptation."""
        return self.http_status


class EngineUnavailableError(EngineClientError):
    """The remote engine is unavailable (disconnected, draining, overloaded, or dead)."""


# Alias for callers expecting EngineRejectionError as the submission/row rejection error type.
EngineRejectionError = EngineRequestError


def error_info_to_exception(
    error_info: ProtoMessage | object,
    *,
    target: str = "",
    phase: int = pb.common_pb2.PHASE_AGGREGATED,
    accepted: bool = True,
) -> EngineRequestError:
    """Convert common_pb2.ErrorInfo into EngineRequestError with phase-aware retry_scope rules."""
    code = int(getattr(error_info, "code", pb.common_pb2.ERROR_CODE_UNSPECIFIED))
    if code == pb.common_pb2.ERROR_CODE_UNSPECIFIED:
        code = pb.common_pb2.ERROR_CODE_INTERNAL
    retry_scope = int(getattr(error_info, "retry_scope", pb.common_pb2.RETRY_SCOPE_NONE))
    # Apply phase-aware RetryScope rules defensively if server left UNSPECIFIED/NONE.
    if accepted and phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        if code in (
            pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
            pb.common_pb2.ERROR_CODE_INTERNAL,
            pb.common_pb2.ERROR_CODE_SLOW_CONSUMER,
            pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND,
            pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE,
            pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
            pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT,
        ):
            retry_scope = pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
    elif (
        phase == pb.common_pb2.PHASE_CONTEXT_ONLY
        and retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
    ):
        retry_scope = pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    has_field_fn = getattr(error_info, "HasField", None)
    raw_field_name = (
        str(getattr(error_info, "field"))
        if callable(has_field_fn) and has_field_fn("field")
        else None
    )
    if raw_field_name is None:
        field_name = None
    elif _LOGICAL_FIELD_RE.fullmatch(raw_field_name) and not any(
        _contains_dotted_segment_seq(raw_field_name, fqdn) for fqdn in _extract_target_fqdns(target)
    ):
        # Preserve standard dotted protobuf field paths (e.g. "sampling.top_k", "sampling") even
        # when a single-label engine hostname collides with a field segment (e.g. "dns:///sampling"),
        # while still redacting dotted FQDN matches (e.g. "internal.corp.example" or
        # "route.internal.corp.example").
        field_name = raw_field_name
    else:
        field_name = redact_addresses(raw_field_name, target)
    msg = redact_addresses(str(getattr(error_info, "message", "")), target)
    return EngineRequestError(
        code=code,
        message=msg,
        retry_scope=retry_scope,
        field=field_name,
        engine_fatal=bool(getattr(error_info, "engine_fatal", False)),
    )


@dataclasses.dataclass(slots=True)
class ClientLogprob:
    """Lightweight Logprob fallback compatible with tensorrt_llm.executor.logprobs.Logprob."""

    logprob: float
    rank: int | None = None


@dataclasses.dataclass(slots=True)
class ClientCompletionOutput:
    """Lightweight CompletionOutput compatible with tensorrt_llm.executor.result.CompletionOutput.

    Used when tensorrt_llm.executor.result cannot be imported (for example pure-CPU environments
    without torch or C++ bindings).
    """

    index: int
    text: str = ""
    token_ids: list[int] = dataclasses.field(default_factory=list)
    cumulative_logprob: float | None = None
    logprobs: list[object] = dataclasses.field(default_factory=list)
    prompt_logprobs: list[object] | None = dataclasses.field(default_factory=list)
    finish_reason: Literal["stop", "length", "timeout", "cancelled"] | None = None
    stop_reason: int | str | None = None
    generation_logits: object = None
    additional_context_outputs: dict[str, object] | None = None
    additional_generation_outputs: dict[str, object] | None = None
    disaggregated_params: object = None
    request_perf_metrics: object = None
    _last_text_len: int = dataclasses.field(default=0, init=False, repr=False)
    _last_token_ids_len: int = dataclasses.field(default=0, init=False, repr=False)
    _last_logprobs_len: int = dataclasses.field(default=0, init=False, repr=False)
    _postprocess_result: object = None
    _spec_dec_counters: object = dataclasses.field(default=None, init=False, repr=False)

    @property
    def length(self) -> int:
        return len(self.token_ids)

    @property
    def routed_experts(self) -> object:
        outs = self.additional_generation_outputs
        if not outs or "routed_experts" not in outs:
            return None
        return outs["routed_experts"]

    @property
    def text_diff(self) -> str:
        return self.text[self._last_text_len :]

    @property
    def token_ids_diff(self) -> list[int]:
        return self.token_ids[self._last_token_ids_len :]

    @property
    def logprobs_diff(self) -> list[object]:
        return self.logprobs[self._last_logprobs_len :]


_LOGPROB_CLS: type | None = None
_COMPLETION_OUTPUT_CLS: type | None = None


def make_logprob(logprob: float, rank: int | None = None) -> object:
    """Instantiate native executor.logprobs.Logprob if available, else ClientLogprob."""
    global _LOGPROB_CLS
    if _LOGPROB_CLS is None:
        try:
            from tensorrt_llm.executor.logprobs import Logprob

            _LOGPROB_CLS = Logprob
        except (ImportError, ModuleNotFoundError):
            _LOGPROB_CLS = ClientLogprob
    return _LOGPROB_CLS(logprob=logprob, rank=rank)


def make_completion_output(index: int) -> object:
    """Instantiate native llmapi.engine_client.result.CompletionOutput if available, else ClientCompletionOutput."""
    global _COMPLETION_OUTPUT_CLS
    if _COMPLETION_OUTPUT_CLS is None:
        try:
            from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

            _COMPLETION_OUTPUT_CLS = CompletionOutput
        except (ImportError, ModuleNotFoundError):
            _COMPLETION_OUTPUT_CLS = ClientCompletionOutput
    return _COMPLETION_OUTPUT_CLS(index=index)
