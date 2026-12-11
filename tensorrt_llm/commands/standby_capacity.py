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

"""Confirm a group's parked capacity from the supervisor's own GPU allocation."""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import aiohttp

from . import standby_nvml
from .standby_launch import (
    Control,
    ControlError,
    _host_key,
    _node_command,
    confirm_sampled_capacity,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _remote_reader(host: str, uuids: list[str]):
    # Keep the host-side reader alive between switches. A command token requires a new
    # NVML read on this connection, so buffered data can never satisfy a later operation.
    code = Path(standby_nvml.__file__).read_text()
    argv = _node_command(host, ["-u", "-c", code])
    child = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert child.stdin is not None and child.stdout is not None
    stdin, stdout = child.stdin, child.stdout
    try:
        async with asyncio.timeout(300 if argv[0] == "srun" else 15):
            stdin.write(json.dumps(uuids).encode() + b"\n")
            await stdin.drain()
            if await stdout.readline() != b"ready\n":
                raise OSError(f"GPU reader on {host} did not start")

        async def measure() -> dict[str, int]:
            token = uuid4().hex
            try:
                async with asyncio.timeout(15):
                    stdin.write(token.encode() + b"\n")
                    await stdin.drain()
                    raw = await stdout.readline()
            except TimeoutError as exc:
                raise ConnectionError(f"GPU reader on {host} timed out") from exc
            try:
                reply_token, values = json.loads(raw)
            except (ValueError, TypeError) as exc:
                raise ConnectionError(f"Invalid response from GPU reader on {host}") from exc
            if (
                reply_token != token
                or not isinstance(values, dict)
                or set(values) != set(uuids)
                or any(type(free) is not int or free < 0 for free in values.values())
            ):
                raise ConnectionError(f"GPU reader on {host} returned a stale or incomplete sample")
            return values

        yield measure
    finally:
        stdin.close()
        if child.returncode is None:
            try:
                await asyncio.wait_for(child.wait(), timeout=2)
            except TimeoutError:
                if child.returncode is None:
                    child.kill()
                await child.wait()


def _allocation(allocation: dict[str, list[str]]) -> dict[str, list[str]]:
    nodes = {_host_key(host): list(ids) for host, ids in allocation.items()}
    devices = [gpu for ids in nodes.values() for gpu in ids]
    if (
        not devices
        or len(devices) != len(set(devices))
        or len(allocation) != len(nodes)
        or any(not uuid or not uuid.isascii() for uuid in devices)
        or any(
            not ids or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host)
            for host, ids in nodes.items()
        )
    ):
        raise ValueError(
            "Capacity supervision requires distinct physical GPU UUIDs on known allocation hosts"
        )
    return nodes


@asynccontextmanager
async def allocation_reader(allocation: dict[str, list[str]]):
    async with AsyncExitStack() as stack:
        nodes = _allocation(allocation)
        readers = []
        for host, uuids in nodes.items():
            if host == "localhost":
                local = stack.enter_context(standby_nvml.nvml_reader(uuids))

                async def read_local() -> dict[str, int]:
                    # Keep the NVML session alive until a pending native call has returned.
                    pending = asyncio.create_task(asyncio.to_thread(local))
                    try:
                        return await asyncio.shield(pending)
                    finally:
                        await pending

                readers.append(read_local)
            else:
                readers.append(await stack.enter_async_context(_remote_reader(host, uuids)))

        async def measure() -> dict[str, int]:
            results = await asyncio.gather(
                *(reader() for reader in readers), return_exceptions=True
            )
            free = {}
            for uuids, result in zip(nodes.values(), results, strict=True):
                if isinstance(result, BaseException):
                    raise result
                if set(result) != set(uuids) or any(
                    type(v) is not int or v < 0 for v in result.values()
                ):
                    raise OSError("Incomplete or invalid physical GPU memory observation")
                free.update(result)
            return free

        yield measure


class CapacitySupervisor:
    def __init__(self, control: Control, group: str, allocation: dict[str, list[str]]) -> None:
        self.control = control
        self.group = group
        self.allocation = _allocation(allocation)

    async def reconcile(self, measure_free: Callable[[], Awaitable[dict[str, int]]]) -> None:
        state = await self.control.call(f"/switch/status/{quote(self.group, safe='')}")
        if state["phase"] == "CHECK_CAPACITY":
            if (
                state["plan"]["group"] != self.group
                or state["plan"]["expected_revision"] + 1 != state["revision"]
            ):
                raise RuntimeError("The parked plan does not own the reported group revision")
            await confirm_sampled_capacity(self.control, self.group, state, measure_free)

    async def run(self, stop: asyncio.Event) -> None:
        if stop.is_set():
            return
        watcher = asyncio.create_task(self._watch())
        stopping = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait((watcher, stopping), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                watcher.result()
        finally:
            watcher.cancel()
            stopping.cancel()
            await asyncio.gather(watcher, stopping, return_exceptions=True)

    async def _watch(self) -> None:
        delay = 0.5
        while True:
            try:
                async with allocation_reader(self.allocation) as measure:
                    while True:
                        try:
                            await self.reconcile(measure)
                            delay = 0.5
                        except (
                            aiohttp.ClientError,
                            ControlError,
                            TimeoutError,
                            RuntimeError,
                        ) as exc:
                            # Losing a race or an HTTP reply cannot authorize another revision.
                            logger.warning(
                                "Capacity confirmation for %s awaits reconciliation: %s",
                                self.group,
                                exc,
                            )
                            delay = min(10.0, 2 * delay)
                        await asyncio.sleep(delay)
            except (OSError, TimeoutError) as exc:
                logger.warning("Cannot sample allocated GPUs for %s: %s", self.group, exc)
                delay = min(10.0, 2 * delay)
                await asyncio.sleep(delay)
