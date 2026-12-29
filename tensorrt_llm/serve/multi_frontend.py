# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Helpers for trtllm-serve multi-frontend serving (``num_serve_frontends > 1``).

The frontends share one executor and one ``SO_REUSEPORT`` port, so a client
cannot pick the process that answers. State that exists once per server lives
in the launcher (frontend 0), which also serves a Unix socket in the
multi-frontend ipc dir: attached frontends forward the routes backed by that
state to it, follow the clock offset it publishes, and watch it for death.
"""

import asyncio
import contextlib
import math
import os
import tempfile
import zlib
from dataclasses import dataclass
from typing import Callable, Optional

import aiohttp
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from tensorrt_llm.logger import logger

LAUNCHER_UDS_NAME = "launcher.sock"
LAUNCHER_UDS_ENV = "TLLM_SERVE_LAUNCHER_UDS"
CLOCK_OFFSET_NAME = "clock_offset"
# Every frontend serves its prefix-tokenization cache on this Unix socket when
# tokenization is routed by conversation.
_TOKENIZATION_UDS_NAME = "tokenize-{}.sock"

# Launcher-owned routes. Attached frontends register them ahead of the local
# handlers, which they shadow since FastAPI matches in registration order.
FORWARDED_ROUTES = (
    ("GET", "/metrics"),
    ("POST", "/kv_cache_events"),
    ("POST", "/start_profile"),
    ("POST", "/stop_profile"),
    ("POST", "/steady_clock_offset"),
    ("GET", "/v1/messages/batches"),
    ("POST", "/v1/messages/batches"),
    ("GET", "/v1/messages/batches/{rest:path}"),
    ("POST", "/v1/messages/batches/{rest:path}"),
    ("DELETE", "/v1/messages/batches/{rest:path}"),
)

# Hop-by-hop and framing headers, which aiohttp sets for the replayed request.
# The rest is forwarded: x-trtllm-msgpack selects the body codec, and auth
# headers feed the --middleware the launcher runs again.
_NOT_FORWARDED_REQUEST_HEADERS = frozenset(
    (
        "accept-encoding",
        "connection",
        "content-length",
        "expect",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    )
)


@dataclass(frozen=True)
class MultiFrontendServing:
    """This process's role in a multi-frontend server.

    ``None`` in place of an instance means single-frontend serving.
    """

    launcher_uds: str
    is_launcher: bool
    launcher_pid: Optional[int] = None  # attached frontends: their parent
    frontend_id: int = 0  # the launcher is frontend 0
    num_frontends: int = 1

    @property
    def is_attached(self) -> bool:
        return not self.is_launcher


def frontend_of_conversation(conversation_id: str, num_frontends: int) -> int:
    """The frontend that serves conversation ``conversation_id``, the same in every process.

    A disaggregated server sends the conversation's context requests to this
    frontend's affinity port, and with tokenization routing this frontend
    tokenizes its prompts, so both must use this mapping.
    """
    # Lone surrogates, which JSON can carry, must not fail the request.
    return zlib.crc32(conversation_id.encode(errors="surrogatepass")) % num_frontends


def tokenization_uds_path(ipc_dir: str, frontend_id: int) -> str:
    """The Unix socket frontend ``frontend_id`` serves its tokenization cache on."""
    return os.path.join(ipc_dir, _TOKENIZATION_UDS_NAME.format(frontend_id))


class LauncherForwarder:
    """Forward HTTP requests from an attached frontend to the launcher."""

    def __init__(self, uds_path: str, timeout_s: float = 120.0):
        self._uds_path = uds_path
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        # Lazy, to bind to the serving loop. These routes are low-rate, so no
        # keep-alive connections to race against a launcher shutting down.
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=self._uds_path, force_close=True),
                timeout=self._timeout,
            )
        return self._session

    async def forward(self, request: Request) -> Response:
        """FastAPI endpoint: replay ``request`` against the launcher verbatim."""
        target = request.url.path
        if request.url.query:
            target = f"{target}?{request.url.query}"
        headers = [
            (k, v)
            for k, v in request.headers.items()
            if k.lower() not in _NOT_FORWARDED_REQUEST_HEADERS
        ]
        body = await request.body()
        try:
            session = await self._get_session()
            # The Unix connector ignores the host.
            async with session.request(
                request.method, f"http://launcher{target}", data=body, headers=headers
            ) as resp:
                content = await resp.read()
                return Response(
                    content=content,
                    status_code=resp.status,
                    media_type=resp.headers.get("Content-Type"),
                )
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as error:
            logger.warning(
                f"Forwarding {request.method} {target} to the launcher frontend failed: {error!r}"
            )
            if isinstance(error, asyncio.TimeoutError):
                status_code = 504
                response_headers = {"x-should-retry": "false"}
                message = (
                    f"The launcher frontend did not respond to {request.url.path} in time; "
                    "the request may still be processed. Check its result before retrying."
                )
            else:
                status_code = 503
                response_headers = None
                message = (
                    f"The launcher frontend that serves {request.url.path} "
                    f"is unavailable: {error!r}"
                )
            return JSONResponse(
                status_code=status_code,
                content={"error": message},
                headers=response_headers,
            )

    async def get_status(self, path: str, timeout_s: float = 5.0) -> Optional[int]:
        """HTTP status of ``GET path`` on the launcher, ``None`` if unreachable."""
        try:
            session = await self._get_session()
            async with session.get(
                f"http://launcher{path}", timeout=aiohttp.ClientTimeout(total=timeout_s)
            ) as resp:
                await resp.read()
                return resp.status
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            return None

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


class SharedClockOffset:
    """The disaggregated server's clock offset, published by the launcher.

    The disaggregated server POSTs it once, but every frontend stamps its own
    requests' perf metrics with it.
    """

    def __init__(self, ipc_dir: str):
        self._path = os.path.join(ipc_dir, CLOCK_OFFSET_NAME)
        self._seen = None

    def publish(self, offset: float) -> None:
        """Launcher side: atomically replace the published offset."""
        fd, tmp = tempfile.mkstemp(prefix=f".{CLOCK_OFFSET_NAME}.", dir=os.path.dirname(self._path))
        try:
            with os.fdopen(fd, "w") as f:
                f.write(repr(float(offset)))
            os.replace(tmp, self._path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def poll(self) -> Optional[float]:
        """The published offset if it changed since the last poll, else None."""
        try:
            with open(self._path) as f:
                offset = float(f.read())
        except (OSError, ValueError):
            return None
        if not math.isfinite(offset) or offset == self._seen:
            return None
        self._seen = offset
        return offset


async def follow_clock_offset(
    shared: SharedClockOffset, apply: Callable[[float], None], interval_s: float = 0.25
) -> None:
    """Attached-frontend loop: apply every offset the launcher publishes."""
    while True:
        offset = shared.poll()
        if offset is not None:
            apply(offset)
        await asyncio.sleep(interval_s)


class AttachedFrontendWatchdog:
    """Detect a lost launcher or engine from an attached frontend.

    An attached frontend owns no workers: by default it exits when the launcher
    process exits or the launcher's ``/health`` fails ``health_failures``
    consecutive times. Setting ``health_failures=None`` disables the periodic
    ``/health`` probe while keeping startup readiness (``wait_until_ready``)
    and parent-PID exit detection, for external gRPC frontends that manage
    their own engine session independently of launcher drain/reconnect.
    ``mark_dead`` is called once.
    """

    def __init__(
        self,
        forwarder: LauncherForwarder,
        launcher_pid: int,
        mark_dead: Callable[[BaseException], None],
        *,
        ppid_interval_s: float = 1.0,
        health_interval_s: float = 5.0,
        health_failures: Optional[int] = 3,
    ):
        self._forwarder = forwarder
        self._launcher_pid = launcher_pid
        self._mark_dead = mark_dead
        self._ppid_interval = ppid_interval_s
        self._health_interval = health_interval_s
        self._health_failures = health_failures
        self._launcher_was_healthy = False

    async def wait_until_ready(self) -> None:
        """Wait for launcher HTTP serving, independently of health authorization.

        Group-startup deadlines and cancellation belong to the launcher.

        Raises:
            RuntimeError: The launcher exits before answering an HTTP probe.
        """
        while True:
            if os.getppid() != self._launcher_pid:
                raise RuntimeError(
                    f"Launcher frontend (pid {self._launcher_pid}) exited during startup"
                )
            status = await self._forwarder.get_status("/health")
            if status is not None:
                self._launcher_was_healthy = status == 200
                return
            await asyncio.sleep(0.1)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        failures = 0
        next_health = loop.time() + self._health_interval
        while True:
            await asyncio.sleep(self._ppid_interval)
            if os.getppid() != self._launcher_pid:
                self._die(f"launcher frontend (pid {self._launcher_pid}) exited")
                return
            if self._health_failures is None:
                continue
            if loop.time() < next_health:
                continue
            next_health = loop.time() + self._health_interval
            status = await self._forwarder.get_status("/health")
            if status == 200:
                self._launcher_was_healthy = True
                failures = 0
                continue
            # Auth-protected health can stay 401; count failures only after a 200.
            if not self._launcher_was_healthy:
                continue
            failures += 1
            if failures >= self._health_failures:
                self._die(
                    f"launcher frontend /health failed {failures} "
                    f"consecutive times (last status: {status})"
                )
                return

    def _die(self, why: str) -> None:
        logger.error(f"Attached frontend lost its engine: {why}")
        self._mark_dead(RuntimeError(f"attached frontend lost its engine: {why}"))
