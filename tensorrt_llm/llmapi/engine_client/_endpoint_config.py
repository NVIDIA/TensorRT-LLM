# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Validate the external engine configuration before the frontend starts."""

import ipaddress
import os
import re
from collections.abc import Mapping

ENGINE_ENDPOINT_ENV = "TLLM_ENGINE_ENDPOINT"
ENGINE_READY_TIMEOUT_ENV = "TLLM_ENGINE_READY_TIMEOUT"
ENGINE_CONTROL_TIMEOUT_ENV = "TLLM_ENGINE_CONTROL_TIMEOUT"
ENGINE_SERVER_INFO_DEBUG_ENV = "TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG"
_TIMEOUTS = (ENGINE_READY_TIMEOUT_ENV, ENGINE_CONTROL_TIMEOUT_ENV)
_TRUTHY_FLAG_VALUES = frozenset({"1", "true", "yes", "on"})

__all__ = [
    "ENGINE_CONTROL_TIMEOUT_ENV",
    "ENGINE_ENDPOINT_ENV",
    "ENGINE_READY_TIMEOUT_ENV",
    "ENGINE_SERVER_INFO_DEBUG_ENV",
    "is_truthy_env_flag",
    "parse_engine_timeout_env",
    "read_engine_endpoint",
    "validate_engine_endpoint",
    "validate_engine_env_overrides",
]


def is_truthy_env_flag(raw: str) -> bool:
    """Return True when ``raw`` matches the truthy boolean environment flag set."""
    return raw.strip().lower() in _TRUTHY_FLAG_VALUES


def _valid_target(target: str, family: str = "") -> bool:
    host, _, port = target.rpartition(":")
    if not host or not (port.isascii() and port.isdigit() and 0 < int(port) < 65536):
        return False
    try:
        if family == "ipv4":
            ipaddress.IPv4Address(host)
        elif host.startswith("[") and host.endswith("]"):
            ipaddress.IPv6Address(host[1:-1])
        else:
            return family != "ipv6" and re.fullmatch(r"[A-Za-z0-9._-]+", host) is not None
    except ValueError:
        return False
    return True


def validate_engine_endpoint(raw_endpoint: str) -> str:
    """Validate and return a normalized ``TLLM_ENGINE_ENDPOINT`` target string."""
    endpoint = raw_endpoint.strip()
    if not endpoint:
        raise ValueError("TLLM_ENGINE_ENDPOINT must not be empty")
    if any(ch.isspace() for ch in endpoint):
        valid = False
    elif endpoint.startswith("unix:///"):
        valid = len(endpoint[len("unix:///") :].lstrip("/")) > 0
    elif endpoint.startswith("unix:"):
        rest = endpoint[len("unix:") :]
        valid = len(rest) > 0 and not rest.startswith("//")
    elif endpoint.startswith("unix-abstract:"):
        valid = len(endpoint[len("unix-abstract:") :]) > 0
    elif endpoint.startswith(("ipv4:", "ipv6:")):
        family, _, targets = endpoint.partition(":")
        valid = all(_valid_target(part, family) for part in targets.split(","))
    else:
        valid = _valid_target(endpoint.removeprefix("dns:///"))
    if not valid:
        raise ValueError(
            "TLLM_ENGINE_ENDPOINT must be host:port (with an IPv6 host in brackets "
            "as in [::1]:8000), dns:///host:port, ipv4:/ipv6: or unix:///path, got "
            f"{endpoint!r}"
        )
    return endpoint


def _timeout(name: str, raw: str) -> float:
    message = f"{name} must be a finite number greater than 0, got {raw!r}"
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(message) from exc
    if not 0 < value < float("inf"):
        raise ValueError(message)
    return value


def parse_engine_timeout_env(env_name: str, default: float) -> float:
    """Read a positive finite timeout or use the caller's default."""
    raw = os.getenv(env_name)
    return default if raw is None else _timeout(env_name, raw)


def read_engine_endpoint() -> str | None:
    """Check the endpoint and its optional timeouts before CLI dispatch."""
    endpoint = os.getenv(ENGINE_ENDPOINT_ENV)
    if endpoint is not None:
        endpoint = validate_engine_endpoint(endpoint)
    for name in _TIMEOUTS:
        raw = os.getenv(name)
        if raw is not None:
            _timeout(name, raw)
            if endpoint is None:
                raise ValueError(f"{name} requires {ENGINE_ENDPOINT_ENV} to be set")
    return endpoint


def validate_engine_env_overrides(
    env_overrides: Mapping[str, object] | None,
    *,
    process_endpoint: str | None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Reject ``env_overrides`` entries that attempt to alter external-engine env settings.

    Args:
        env_overrides: Mapping of requested environment overrides, or ``None``.
        process_endpoint: Validated ``TLLM_ENGINE_ENDPOINT`` already set in the process
            environment, or ``None`` if unset.
        environ: Process environment mapping to inspect for non-endpoint variables;
            defaults to ``os.environ``.

    Raises:
        ValueError: If any protected ``TLLM_ENGINE_*`` variable in ``env_overrides``
            differs from the active process value (for ``TLLM_ENGINE_ENDPOINT`` and the
            timeout variables, an unset process variable cannot be supplied via
            ``env_overrides``; for ``TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG``, unset means
            falsy) or has an invalid timeout value.
    """
    if not env_overrides:
        return
    env = os.environ if environ is None else environ
    for name in (ENGINE_ENDPOINT_ENV, *_TIMEOUTS, ENGINE_SERVER_INFO_DEBUG_ENV):
        if name not in env_overrides:
            continue
        override = str(env_overrides[name]).strip()
        if name == ENGINE_SERVER_INFO_DEBUG_ENV:
            if is_truthy_env_flag(override) == is_truthy_env_flag(env.get(name, "")):
                continue
        else:
            current = process_endpoint if name == ENGINE_ENDPOINT_ENV else env.get(name)
            if current is not None:
                if name in _TIMEOUTS:
                    if _timeout(name, override) == _timeout(name, current):
                        continue
                elif override == current.strip():
                    continue
        raise ValueError(
            f"{name} must be set in the process environment and does not allow "
            "env_overrides to change it."
        )
