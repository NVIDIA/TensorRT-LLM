# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The serve gate: ``trtllm-serve`` starts the unit's target and answers over HTTP.

The gate starts ``trtllm-serve <checkpoint>`` on the tree under test with the
LLM-API options the e2e test builds its engine from, at the member's topology, waits for
``/health`` and sends the unit's boot workload as completions and image chats. It passes when the server became
healthy and every answer is HTTP 200 with non-empty text. The job is
``serve_driver.py``, run under the
tree's interpreter. Owed only when ``verification.<feature>.serve`` or ``profile`` says so.
"""

from __future__ import annotations

import json
import shlex
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ..infra.compute import steps
from ..infra.compute.commands import ended_early
from ..infra.compute.environment import LLMAPI_LAUNCH, RunEnvironment
from ..infra.files import write_text_atomic
from ..spec.task_schema import (
    PROFILE_BRINGUP,
    PROFILE_CERTIFIED,
    PROFILE_SMOKE,
    TaskSchemaError,
    bounds_server_length,
    parse_parallel_segment,
    profile_of,
)
from . import check_runtime
from .boot import DEFAULT_BOOT_IMAGE_PROMPT, BootSpec, resolve_boot_spec
from .check_config import check_configuration, order_members_by_cost
from .check_runtime import (
    BOOT_TIMEOUT_S,
    MODE_REQUIRE,
    MODELING_V2_ENV,
    ShellRunner,
    default_shell_runner,
    gate_workdir,
    with_mode,
)
from .harness import serve_driver, workload_io
from .verdict import GateResult, inspect_tree, lost_session, verdict_factory

GATE_NAME = "serve"

#: The driver script, run as a file under the measured tree's interpreter.
SERVE_DRIVER = Path(__file__).resolve().parent / "harness" / "serve_driver.py"

COMPLETIONS = "/v1/completions"
CHAT_COMPLETIONS = "/v1/chat/completions"

#: Seconds one request may take once the server is healthy.
REQUEST_TIMEOUT_S = 600
#: Seconds the job may spend stopping the server and reaping its ranks: the
#: launcher's grace, then the device holders' (``infra/compute/server_runtime.py:reap``)
#: and the driver releasing their memory.
TEARDOWN_S = 600


@dataclass(frozen=True)
class ServeSpec:
    """``verification.<feature>.serve``: whether the contract owes the serve gate, and what it sends."""

    enabled: bool = False
    prompt: str | None = None
    max_tokens: int | None = None
    #: Seconds the server may take to answer ``/health``.
    timeout: int = BOOT_TIMEOUT_S
    #: Environment variables the server runs under.
    env: Mapping[str, str] | None = None

    def wall_time(self, requests: int) -> int:
        """The server startup limit plus request and teardown time."""
        return self.timeout + requests * REQUEST_TIMEOUT_S + TEARDOWN_S

    @classmethod
    def from_task(cls, task_data: Mapping[str, Any], unit: str | None = None) -> "ServeSpec":
        """Default serve settings derived from ``profile`` and bounded sequence length."""
        level = profile_of(task_data, unit)
        if level in (PROFILE_SMOKE, PROFILE_BRINGUP):
            enabled = False
        elif level == PROFILE_CERTIFIED:
            enabled = True
        else:
            enabled = bounds_server_length(task_data.get("accuracy") or {})
        return cls(enabled=enabled)

    @classmethod
    def from_test(cls, test: Any) -> "ServeSpec":
        """Serve settings from a ``verification.Test``."""
        default = cls()
        return cls(
            enabled=True,
            prompt=test.prompt,
            max_tokens=test.max_tokens,
            timeout=int(test.timeout or default.timeout),
            env={str(k): str(v) for k, v in (test.env or {}).items()} if test.env else None,
        )


def _width(member: str) -> int:
    try:
        return parse_parallel_segment(member)[1] or 0
    except TaskSchemaError:
        return 0


def serve_member(members: Sequence[str]) -> str:
    """The member a unit's serve check runs at: the widest, the cheapest to start among equals.

    The server's own path is the same at every member, and the widest is the
    one a checkpoint too large for fewer devices still fits at.
    """
    return max(order_members_by_cost(members), key=_width)


def delivery_member(members: Sequence[str]) -> str | None:
    """The one-rank member the delivered tree is also served at, when :func:`serve_member` is wider.

    One rank serves in one process, with no ``mpirun`` and no launcher. ``None``
    when the unit has no one-rank member, or serves at one rank already.
    """
    if _width(serve_member(members)) <= 1:
        return None
    single = [m for m in order_members_by_cost(members) if _width(m) == 1]
    return single[0] if single else None


def write_serve_options(
    path: str | Path,
    task_data: Mapping[str, Any],
    environment: RunEnvironment,
    *,
    unit: str | None,
    member: str | None,
) -> Path:
    """The unit's LLM-API options as the e2e test builds its engine, as one ``--config`` file.

    Written in the serve check's own directory, so no other check rewrites a
    file its job may be reading.
    """
    config = check_configuration(
        task_data, environment, unit=unit, features=None, max_tokens=64, member=member
    )
    merged = dict(config["llm"])
    merged.pop("model")
    merged["modeling_v2"] = environment.env.get(MODELING_V2_ENV, MODE_REQUIRE)
    header = "# GENERATED by the serve gate from the shared check configuration. Do not edit.\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(target, header + yaml.safe_dump(merged, sort_keys=True))
    return target


def serve_args(
    task_data: Mapping[str, Any],
    environment: RunEnvironment,
    *,
    member: str | None,
    options: str | Path,
) -> list[str]:
    """Public config plus accuracy-specific request limits."""
    accuracy = task_data.get("accuracy") or {}
    args = ["--config", str(options)]
    for flag in ("max_seq_len", "max_batch_size"):
        if accuracy.get(flag) is not None:
            args.append(f"--{flag}={accuracy[flag]}")
    return args


def serve_requests(
    task_data: Mapping[str, Any], spec: ServeSpec, boot: BootSpec
) -> list[dict[str, Any]]:
    """Serve the boot workload. An explicit serve prompt replaces its text completions.

    The chat endpoint renders its own image placeholders. For a pre-rendered image
    prompt it uses the standard image question with the original images.
    """
    workload = boot.requests(task_data.get("trtllm_repo_path"))
    texts = [item["prompt"] for item in workload if not item.get("images")]
    if spec.prompt is not None:
        texts = [spec.prompt]
    common = {
        "model": str(task_data["checkpoint_path"]),
        "max_tokens": spec.max_tokens if spec.max_tokens is not None else boot.max_tokens,
        "temperature": 0.0,
    }
    requests = [
        {
            "id": f"text{index}" if index else "text",
            "endpoint": COMPLETIONS,
            "body": {**common, "prompt": prompt},
        }
        for index, prompt in enumerate(texts)
    ]
    images = (item for item in workload if item.get("images"))
    for index, item in enumerate(images):
        # The chat endpoint applies its own template and image placeholders.
        prompt = DEFAULT_BOOT_IMAGE_PROMPT if item.get("render") == "raw" else item["prompt"]
        content = [
            {"type": "text", "text": prompt},
            *({"type": "image_url", "image_url": {"url": path}} for path in item["images"]),
        ]
        requests.append(
            {
                "id": f"image{index}" if index else "image",
                "endpoint": CHAT_COMPLETIONS,
                "body": {**common, "messages": [{"role": "user", "content": content}]},
            }
        )
    return requests


def serve_command(environment: RunEnvironment, spec_path: str | Path) -> str:
    """The driver's launch over ``spec_path``: one process, which creates the server's ranks itself.

    Across nodes the server is one step and the driver its client (the spec's ``attach``).
    """
    driver = f"{shlex.quote(str(SERVE_DRIVER))} --spec {shlex.quote(str(spec_path))}"
    if environment.nodes <= 1:
        return environment.python_command(driver, single_process=True)
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    address = spec["attach"]["address"]
    server = [spec["model"], "--host", "0.0.0.0", "--port", "0", "--report_addr", address]  # nosec B104
    world = steps.World(
        name="server",
        ranks=environment.ntasks,
        node=0,
        nodes=environment.nodes,
        devices=tuple(range(environment.gpus_per_node or 0)),
        argv=shlex.join([LLMAPI_LAUNCH, "trtllm-serve", *server, *spec["serve_args"]]),
    )
    script = steps.servers_script(
        environment.step,
        [world],
        directory=Path(address).parent,
        nodes=environment.nodes,
        client=f"{shlex.quote(environment.python)} {driver}",
    )
    return f"bash {shlex.quote(str(script))}"


def judge(
    output: str,
    requests: Sequence[Mapping[str, Any]],
    returncode: int = 0,
) -> tuple[bool, str, tuple[str, ...]]:
    """What the driver's output says: passed, why, and what a reader should see besides.

    Read from the driver's records only, never from the server's log.
    """
    servers = workload_io.parse_marked(output, serve_driver.SERVER_MARKER)
    if not servers:
        return False, f"the serve driver exited {returncode} before it reported the server", ()
    server = servers[-1]
    warnings: tuple[str, ...] = ()
    if server.get("left"):
        warnings = (f"pid(s) {server['left']} still held the server's devices after it stopped",)
    if not server.get("healthy"):
        cause = f" -- {server['cause']}" if server.get("cause") else ""
        return (
            False,
            f"trtllm-serve never became healthy: {server.get('error') or 'no reason given'}"
            f"{cause} (log {server.get('log')})",
            warnings,
        )
    answers = {
        int(r.get("index", -1)): r
        for r in workload_io.parse_marked(output, workload_io.RECORD_MARKER)
    }
    problems: list[str] = []
    for index, request in enumerate(requests):
        record = answers.get(index)
        where = f"{request['id']} ({request['endpoint']})"
        if record is None:
            problems.append(f"{where}: no answer recorded")
        elif record.get("status") != 200:
            status = record.get("status")
            got = f"HTTP {status}" if status is not None else "no response"
            problems.append(f"{where}: {got}: {str(record.get('error') or '')[:200]}")
        elif not str(record.get("text") or "").strip():
            problems.append(f"{where}: empty text (finish_reason {record.get('finish_reason')})")
    if problems:
        return False, "trtllm-serve came up, but " + "; ".join(problems), warnings
    if returncode != 0:
        return False, f"every answer came back, but the serve driver exited {returncode}", warnings
    said = "; ".join(
        f"{request['id']}: {str(answers[i].get('text'))[:40]!r}"
        for i, request in enumerate(requests)
    )
    return (
        True,
        f"trtllm-serve healthy after {server.get('boot_s')}s and answered {len(requests)} "
        f"request(s) with text ({said})",
        warnings,
    )


def run_serve_gate(
    environment: RunEnvironment,
    *,
    task_data: Mapping[str, Any],
    workdir: str | Path,
    runner: ShellRunner = default_shell_runner,
    features: Any | None = None,
    unit: str | None = None,
    member: str | None = None,
    spec: ServeSpec | None = None,
    boot: BootSpec | None = None,
    target_rel: str = "",
) -> GateResult:
    """Serve the unit's target with ``trtllm-serve``, ask it, and stop it.

    ``boot`` is the unit's boot workload (default :func:`~.boot.resolve_boot_spec`
    over ``features``).
    """
    spec = spec or ServeSpec.from_task(task_data, unit)
    _verdict = verdict_factory(inspect_tree(task_data))

    env = with_mode(replace(environment, env={**environment.env, **(spec.env or {})}), MODE_REQUIRE)
    if boot is None:
        boot = resolve_boot_spec(
            task_data, unit, task_data.get("features") if features is None else features
        )
    directory = gate_workdir(workdir)
    models = check_runtime.observe_model_cores(directory) if target_rel else None
    if models is not None:
        env = replace(env, env={**env.env, check_runtime.MODEL_CORES_ENV: str(models)})
    tag = f"{unit or 'unit'}.{member or 'member'}"
    options = write_serve_options(
        directory / f"serve.{tag}.llm_api.yaml", task_data, env, unit=unit, member=member
    )
    requests = serve_requests(task_data, spec, boot)
    driver_spec = {
        "model": str(task_data["checkpoint_path"]),
        "serve_args": serve_args(task_data, env, member=member, options=options),
        "world_size": _width(member or "") or env.world_size,
        "server_log": str(directory / f"serve.{tag}.server.log"),
        "boot_timeout": spec.timeout,
        "request_timeout": REQUEST_TIMEOUT_S,
        "requests": requests,
    }
    if env.nodes > 1:
        at = directory / f"serve.{tag}.steps"
        driver_spec["server_log"] = str(at / "server.log")
        driver_spec["attach"] = {
            "address": str(at / "address.server"),
            "exit": str(at / "exit.server"),
        }
    spec_path = directory / f"serve.{tag}.json"
    write_text_atomic(spec_path, json.dumps(driver_spec, indent=1, ensure_ascii=False))
    command = serve_command(env, spec_path)
    timeout = spec.wall_time(len(requests))

    started = time.monotonic()
    result = runner(command, None, timeout)
    combined = result.stdout + result.stderr
    ran = dict(
        name=GATE_NAME,
        member=member,
        command=command,
        duration_s=time.monotonic() - started,
        stdout_tail="\n".join(combined.splitlines()[-40:]),
    )
    if result.infrastructure:
        return _verdict(**lost_session(result), **ran)
    if result.timed_out:
        return _verdict(passed=False, detail=ended_early(result, timeout), **ran)
    passed, detail, warnings = judge(combined, requests, result.returncode)
    if passed and models is not None:
        passed, observed = check_runtime.check_model_cores(models, target_rel, env.ntasks)
        detail = f"{observed}; {detail}"
    return _verdict(passed=passed, detail=detail, warnings=warnings, **ran)


__all__ = [
    "CHAT_COMPLETIONS",
    "COMPLETIONS",
    "GATE_NAME",
    "SERVE_DRIVER",
    "ServeSpec",
    "delivery_member",
    "judge",
    "run_serve_gate",
    "serve_args",
    "serve_command",
    "serve_member",
    "serve_requests",
    "write_serve_options",
]
