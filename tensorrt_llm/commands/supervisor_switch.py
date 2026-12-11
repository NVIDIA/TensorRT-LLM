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
"""Switch one resident group to a complete, previously reported profile."""

import argparse
import asyncio
import json
import os
import time
import uuid
from urllib.parse import quote

import aiohttp

from tensorrt_llm.commands.standby_launch import Control, ControlError
from tensorrt_llm.serve.switch_transaction import ResourceGroup


def _is_placed(state: dict, targets: set[str]) -> bool:
    return (
        set(state["active"]) == targets
        and set(state["routes"]) == targets
        and all(route == "open" for route in state["routes"].values())
        and all(state["instances"].get(name) for name in targets)
    )


async def switch(control: Control, group: str, profile: str) -> dict:
    declaration = await control.call("/switch/topology")
    if group not in declaration["groups"]:
        raise ValueError(f"Unknown worker group {group!r}")
    config = ResourceGroup.model_validate(declaration["groups"][group])
    if profile not in config.profiles:
        raise ValueError(f"Unknown profile {profile!r} in group {group!r}")
    targets = config.profiles[profile]
    wanted = set(targets)
    path = f"/switch/status/{quote(group, safe='')}"
    deadline = time.monotonic() + config.soft_drain_seconds + 8 * config.timeout_seconds + 60

    async def read_status() -> dict:
        while True:
            try:
                return await control.call(path)
            except (aiohttp.ClientError, TimeoutError, ControlError) as error:
                if isinstance(error, ControlError) and error.status < 500:
                    raise
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(0.5)

    state = await read_status()
    if state.get("launch") or not all(state["instances"].get(n) for n in targets):
        raise RuntimeError(f"Group {group!r} has not finished preparing profile {profile!r}")

    terminal = {"IDLE", "COMMITTED", "ABORTED"}
    if state["phase"] in terminal:
        if _is_placed(state, wanted):
            return state
        plan = dict(
            group=group,
            expected_revision=state["revision"],
            operation_id=uuid.uuid4().hex,
            sources=state["active"],
            targets=list(targets),
        )
        timeout = config.soft_drain_seconds + 4 * config.timeout_seconds + 30
        for attempt in range(2):
            try:
                state = await control.call("/switch", plan, timeout=timeout)
                break
            except (aiohttp.ClientError, TimeoutError, ControlError) as error:
                conflict = isinstance(error, ControlError) and error.status == 409
                if isinstance(error, ControlError) and error.status < 500 and not conflict:
                    raise
                state = await read_status()
                accepted = state.get("plan") or {}
                if (
                    state["revision"] == plan["expected_revision"] + 1
                    and accepted.get("group") == group
                    and accepted.get("expected_revision") == plan["expected_revision"]
                    and set(accepted.get("targets", [])) == wanted
                    and set(accepted.get("sources", [])) == set(plan["sources"])
                ):
                    plan = accepted
                    break
                if conflict or attempt or state["revision"] != plan["expected_revision"]:
                    raise
                # The request can have been lost before acceptance. Repeat exactly that plan.
    else:
        plan = state.get("plan")
        if not plan or plan["group"] != group or set(plan["targets"]) != wanted:
            raise RuntimeError(f"Group {group!r} is busy in {state['phase']}")
    revision = plan["expected_revision"] + 1
    while state.get("plan") == plan and state["revision"] == revision:
        if state["phase"] == "COMMITTED" and _is_placed(state, wanted):
            return state
        if state["phase"] in terminal or state.get("last_error"):
            raise RuntimeError(
                f"Switch {plan['operation_id']} in {state['phase']}: {state.get('last_error')}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Group {group!r} operation {plan['operation_id']} remains in {state['phase']}"
            )
        await asyncio.sleep(0.5)
        state = await read_status()
    raise RuntimeError(
        f"Group {group!r} changed while waiting for operation {plan['operation_id']}"
    )


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="trtllm-supervisor switch", description=__doc__)
    parser.add_argument("--group", required=True, metavar="GROUP")
    parser.add_argument("--to", required=True, metavar="PROFILE")
    parser.add_argument("--coordinator", default="http://127.0.0.1:7999")
    args = parser.parse_args(argv)
    key = os.environ.get("TRTLLM_RUNTIME_CONTROL_API_KEY")
    if not key:
        parser.error("Set TRTLLM_RUNTIME_CONTROL_API_KEY for signed management requests")

    async def run() -> None:
        async with aiohttp.ClientSession() as session:
            result = await switch(Control(session, args.coordinator, key), args.group, args.to)
            print(json.dumps(result))

    asyncio.run(run())
