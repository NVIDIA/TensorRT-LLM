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
"""The environment switches of the cross-worker shared L1 (TRTLLM_KV_L1_GLOBAL, on top of TRTLLM_KV_L1_PEER).

Pure Python. Every variable must be set identically on every rank of a context server: the switch decides whether
the ranks enter the start-up allgather of their side-channel endpoints.
"""

import ipaddress
import math
import os
from dataclasses import dataclass
from typing import List, Optional

from .settings import l1_peer_enabled

__all__ = ["GLOBAL_ENV", "GlobalSettings", "allowed_networks", "l1_global_enabled"]

#: Set to 1 (with TRTLLM_KV_L1_PEER=1) to let a context rank also load a cached prefix from a rank of ANOTHER context
#: worker, named by the frontend's donor hint, over NVLink. Anything else, or unset, is off: phase A exactly.
GLOBAL_ENV = "TRTLLM_KV_L1_GLOBAL"
#: Address advertised to the frontend for this rank's side channel: an IP, a host name, or an interface name
#: (e.g. eth0). Unset: the address the host name resolves to (a non-loopback one), else the default route's.
HOST_ENV = "TRTLLM_KV_L1_GLOBAL_HOST"
#: TCP port of the side channel: 0 (default) picks a free one in [40000, 60000).
PORT_ENV = "TRTLLM_KV_L1_GLOBAL_PORT"
#: GiB of pages a donor keeps pinned for other workers at most (on top of TRTLLM_KV_L1_PEER_MAX_PIN_GIB).
MAX_PIN_GIB_ENV = "TRTLLM_KV_L1_GLOBAL_MAX_PIN_GIB"
#: Pins a donor holds for other workers at most.
MAX_PINS_ENV = "TRTLLM_KV_L1_GLOBAL_MAX_PINS"
#: Tokens a cross-worker load must add over what the target's worker already holds, at least.
MIN_TOKENS_ENV = "TRTLLM_KV_L1_GLOBAL_MIN_TOKENS"
#: Seconds from the pin request to the donor's grant (or decline) before the target gives the route up.
GRANT_TIMEOUT_ENV = "TRTLLM_KV_L1_GLOBAL_GRANT_TIMEOUT_S"
#: Seconds a claimed load waits after the grant for the donor's READY (its stream retired the pages' writes).
READY_TIMEOUT_ENV = "TRTLLM_KV_L1_GLOBAL_READY_TIMEOUT_S"
#: Seconds a donor keeps a pin for another worker at most; it closes it on its own afterwards. The target starts no
#: copy later than LEASE - LEASE_MARGIN after it asked for the pin (checked after its own pages are free, right
#: before the copies are issued; the margin covers the copy itself).
LEASE_ENV = "TRTLLM_KV_L1_GLOBAL_LEASE_S"
LEASE_MARGIN_ENV = "TRTLLM_KV_L1_GLOBAL_LEASE_MARGIN_S"
#: Milliseconds the target's reservation may wait for a grant still in flight (0: never wait), only for a hint that
#: promises at least WAIT_MIN_TOKENS more than the worker holds.
OFFER_WAIT_ENV = "TRTLLM_KV_L1_GLOBAL_OFFER_WAIT_MS"
WAIT_MIN_TOKENS_ENV = "TRTLLM_KV_L1_GLOBAL_WAIT_MIN_TOKENS"
#: Pin requests a target keeps in flight at most (further hints are skipped until replies come back).
MAX_INFLIGHT_ENV = "TRTLLM_KV_L1_GLOBAL_MAX_INFLIGHT"
#: Seconds to wait for a donor's export (first use of that donor) before giving up; mapping it is not counted.
IMPORT_TIMEOUT_ENV = "TRTLLM_KV_L1_GLOBAL_IMPORT_TIMEOUT_S"
#: Seconds a donor's mapping may go unused before it is unmapped (it keeps the donor's memory allocated); 0: never.
IDLE_UNMAP_ENV = "TRTLLM_KV_L1_GLOBAL_IDLE_UNMAP_S"
#: A donor that timed out FAILURES times in a row (or failed to import) is skipped for COOLDOWN seconds.
COOLDOWN_ENV = "TRTLLM_KV_L1_GLOBAL_COOLDOWN_S"
FAILURES_ENV = "TRTLLM_KV_L1_GLOBAL_FAILURES"
#: Networks a hint's endpoint may be in, as comma-separated CIDRs ("*": any address, host names included). Unset: the
#: /16 of this rank's advertised address. A hint names an endpoint this rank connects to and sends the prompt to.
ALLOW_ENV = "TRTLLM_KV_L1_GLOBAL_ALLOW"
#: 1 (default): the attention-DP router scores ranks with the hinted prefix as reachable (it is, from every rank);
#: 0: hints do not change routing.
SCORE_ENV = "TRTLLM_KV_L1_GLOBAL_SCORE"
#: Seconds between the periodic INFO lines (0: none).
REPORT_ENV = "TRTLLM_KV_L1_GLOBAL_REPORT_S"

_GIB = 1 << 30


def allowed_networks(allow: str, own_address: str) -> Optional[List["ipaddress.IPv4Network"]]:
    """The networks hint endpoints may be in (`ALLOW_ENV`); None: any. Default: the /16 of `own_address`."""
    if allow == "*":
        return None
    if not allow:
        return [ipaddress.ip_network(f"{own_address}/16", strict=False)]
    try:
        return [
            ipaddress.ip_network(part.strip(), strict=False)
            for part in allow.split(",")
            if part.strip()
        ]
    except ValueError as exc:
        raise ValueError(f"{ALLOW_ENV}={allow!r}: {exc}") from None


def l1_global_enabled() -> bool:
    """Both switches on; the only variables read while the feature is off."""
    return l1_peer_enabled() and os.environ.get(GLOBAL_ENV, "0") == "1"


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
class GlobalSettings:
    """What the environment asks of the cross-worker shared L1."""

    host: str = ""
    port: int = 0
    max_pin_bytes: int = 4 * _GIB
    max_pins: int = 64
    min_tokens: int = 1024
    grant_timeout_s: float = 2.0
    ready_timeout_s: float = 10.0
    lease_s: float = 60.0
    lease_margin_s: float = 15.0
    offer_wait_s: float = 0.020
    wait_min_tokens: int = 4096
    max_inflight: int = 32
    import_timeout_s: float = 10.0
    idle_unmap_s: float = 600.0
    cooldown_s: float = 30.0
    failures: int = 3
    score: bool = True
    report_s: float = 30.0
    allow: str = ""

    @classmethod
    def from_env(cls) -> "GlobalSettings":
        """The settings, or ValueError naming the variable that is malformed or inconsistent."""
        settings = cls(
            host=os.environ.get(HOST_ENV, "").strip(),
            port=int(_number(PORT_ENV, 0)),
            max_pin_bytes=int(_number(MAX_PIN_GIB_ENV, 4.0) * _GIB),
            max_pins=int(_number(MAX_PINS_ENV, 64)),
            min_tokens=int(_number(MIN_TOKENS_ENV, 1024)),
            grant_timeout_s=_number(GRANT_TIMEOUT_ENV, 2.0),
            ready_timeout_s=_number(READY_TIMEOUT_ENV, 10.0),
            lease_s=_number(LEASE_ENV, 60.0),
            lease_margin_s=_number(LEASE_MARGIN_ENV, 15.0),
            offer_wait_s=_number(OFFER_WAIT_ENV, 20.0) / 1e3,
            wait_min_tokens=int(_number(WAIT_MIN_TOKENS_ENV, 4096)),
            max_inflight=int(_number(MAX_INFLIGHT_ENV, 32)),
            import_timeout_s=_number(IMPORT_TIMEOUT_ENV, 10.0),
            idle_unmap_s=_number(IDLE_UNMAP_ENV, 600.0),
            cooldown_s=_number(COOLDOWN_ENV, 30.0),
            failures=max(1, int(_number(FAILURES_ENV, 3))),
            score=os.environ.get(SCORE_ENV, "1") != "0",
            report_s=_number(REPORT_ENV, 30.0),
            allow=os.environ.get(ALLOW_ENV, "").strip(),
        )
        if settings.port > 65535:
            raise ValueError(f"{PORT_ENV}={settings.port} is not a TCP port")
        if settings.lease_s <= settings.lease_margin_s:
            raise ValueError(
                f"{LEASE_ENV}={settings.lease_s:g} must exceed {LEASE_MARGIN_ENV}={settings.lease_margin_s:g}"
            )
        allowed_networks(settings.allow, "127.0.0.1")  # malformed: raises here, on every rank alike
        return settings

    @property
    def copy_window_s(self) -> float:
        """Seconds after its pin request within which a target may still start copying a granted pin."""
        return self.lease_s - self.lease_margin_s

    def describe(self) -> str:
        return (
            f"pin cap {self.max_pin_bytes / _GIB:.2f} GiB / {self.max_pins} pins, min {self.min_tokens} tokens, "
            f"grant timeout {self.grant_timeout_s:g}s, ready timeout {self.ready_timeout_s:g}s, lease "
            f"{self.lease_s:g}s (margin {self.lease_margin_s:g}s), offer wait {1e3 * self.offer_wait_s:g} ms "
            f"(>= {self.wait_min_tokens} tokens), {self.max_inflight} in flight, cooldown {self.cooldown_s:g}s "
            f"after {self.failures} failures, routing score {'on' if self.score else 'off'}"
        )
