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
"""The environment switches of the intra-worker shared L1 (see the package docstring).

Pure Python: read by the executor, the router, the Mooncake store connector and the tests. Every variable must be set
identically on every rank of a server -- the switch decides whether the ranks enter two start-up collectives.
"""

import math
import os
from dataclasses import dataclass

__all__ = [
    "L1_PEER_ENV",
    "PeerSettings",
    "l1_peer_enabled",
]

#: Set to 1 to let a context DEP rank load a cached prefix from another rank of the same worker over NVLink (fabric
#: memory). Anything else, or unset, is off and changes nothing.
L1_PEER_ENV = "TRTLLM_KV_L1_PEER"
#: GiB of KV pages a donor rank keeps pinned for its peers at most; a pin that would exceed it is declined.
MAX_PIN_GIB_ENV = "TRTLLM_KV_L1_PEER_MAX_PIN_GIB"
DEFAULT_MAX_PIN_GIB = 8.0
#: Tokens a peer load must add over the target rank's own match, at least (rounded to whole blocks).
MIN_TOKENS_ENV = "TRTLLM_KV_L1_PEER_MIN_TOKENS"
DEFAULT_MIN_TOKENS = 512
#: Seconds a dispatched peer load waits for the donor's grant before it fails (the request restarts).
GRANT_TIMEOUT_ENV = "TRTLLM_KV_L1_PEER_GRANT_TIMEOUT_S"
DEFAULT_GRANT_TIMEOUT_S = 5.0
#: Seconds a route may stay unused (its request not reserved on the target) before the target releases the pin.
ROUTE_TTL_ENV = "TRTLLM_KV_L1_PEER_ROUTE_TTL_S"
DEFAULT_ROUTE_TTL_S = 10.0
#: Seconds between the periodic INFO lines (0: no periodic lines).
REPORT_ENV = "TRTLLM_KV_L1_PEER_REPORT_S"
DEFAULT_REPORT_S = 30.0
#: How a peer's pool is mapped: "ro" (read-only, falls back to read-write if the driver refuses) or "rw".
ACCESS_ENV = "TRTLLM_KV_L1_PEER_ACCESS"
DEFAULT_ACCESS = "ro"
#: 1 (default): a peer load's copies go out as one cudaMemcpyBatchAsync call (falls back to one cudaMemcpyAsync per
#: copy, for the rest of the process, if the API is missing or refuses); 0: always one call per copy.
BATCHED_COPIES_ENV = "TRTLLM_KV_L1_PEER_BATCHED_COPIES"
#: Seconds `shutdown` waits for every peer to report it unmapped this rank's pool before the KV cache manager frees it.
SHUTDOWN_WAIT_ENV = "TRTLLM_KV_L1_PEER_SHUTDOWN_WAIT_S"
DEFAULT_SHUTDOWN_WAIT_S = 10.0

_GIB = 1 << 30


def l1_peer_enabled() -> bool:
    """L1_PEER_ENV, the only variable read while the feature is off."""
    return os.environ.get(L1_PEER_ENV, "0") == "1"


def _number(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}={raw!r} must be a finite number >= 0")
    return value


@dataclass(frozen=True)
class PeerSettings:
    """What the environment asks of the shared L1."""

    max_pin_bytes: int = int(DEFAULT_MAX_PIN_GIB * _GIB)
    min_tokens: int = DEFAULT_MIN_TOKENS
    grant_timeout_s: float = DEFAULT_GRANT_TIMEOUT_S
    route_ttl_s: float = DEFAULT_ROUTE_TTL_S
    report_s: float = DEFAULT_REPORT_S
    read_only: bool = True
    batched_copies: bool = True
    shutdown_wait_s: float = DEFAULT_SHUTDOWN_WAIT_S

    @classmethod
    def from_env(cls) -> "PeerSettings":
        """The settings, or ValueError naming the variable that is malformed."""
        access = os.environ.get(ACCESS_ENV, DEFAULT_ACCESS).strip().lower() or DEFAULT_ACCESS
        if access not in ("ro", "rw"):
            raise ValueError(f"{ACCESS_ENV}={access!r} must be 'ro' or 'rw'")
        return cls(
            max_pin_bytes=int(_number(MAX_PIN_GIB_ENV, DEFAULT_MAX_PIN_GIB) * _GIB),
            min_tokens=int(_number(MIN_TOKENS_ENV, DEFAULT_MIN_TOKENS)),
            grant_timeout_s=_number(GRANT_TIMEOUT_ENV, DEFAULT_GRANT_TIMEOUT_S),
            route_ttl_s=_number(ROUTE_TTL_ENV, DEFAULT_ROUTE_TTL_S),
            report_s=_number(REPORT_ENV, DEFAULT_REPORT_S),
            read_only=access == "ro",
            batched_copies=os.environ.get(BATCHED_COPIES_ENV, "1") != "0",
            shutdown_wait_s=_number(SHUTDOWN_WAIT_ENV, DEFAULT_SHUTDOWN_WAIT_S),
        )

    def describe(self) -> str:
        return (
            f"pin cap {self.max_pin_bytes / _GIB:.2f} GiB, min {self.min_tokens} tokens, grant timeout "
            f"{self.grant_timeout_s:g}s, route TTL {self.route_ttl_s:g}s, access {'ro' if self.read_only else 'rw'}, "
            f"{'batched' if self.batched_copies else 'per-copy'} D2D copies"
        )
