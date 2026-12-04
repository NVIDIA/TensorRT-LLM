# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The disagg gate: a benchmark scored across the hop of disaggregated serving.

A test under ``verification.disagg`` states **a deployment** (``deployment``): the tree's
three files (``config`` for ``trtllm-serve disaggregated -c``, the ``context`` and
``generation`` servers' ``--config``). The flow serves it, reading only each side's
``num_instances`` and a server's ``tensor_parallel_size`` x ``pipeline_parallel_size``
(:func:`plan_layout`), and holds the test's benchmark, run through the proxy
(``harness/disagg_driver.py``) under its ``evaluator_kwargs``, to the threshold ``accuracy_core``
holds the same references row to (``checks/eval_score.py``).

A ``pytest`` test under ``verification.disagg`` is not this gate's: it runs as any other
pytest test of the spec (``checks/user_tests.py``).
"""

from __future__ import annotations

import shlex
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ..infra.compute import steps
from ..infra.compute.commands import ended_early
from ..infra.compute.environment import LLMAPI_LAUNCH, RunEnvironment
from ..spec.task_schema import ACCURACY_FIELD, DISAGG_SIDES, gpus_per_node
from ..spec.verification import (
    BENCHMARKS,
    DEFAULT_DISAGG_TIMEOUT_S,
    DEPLOYMENT_FILES,
    RUN_DISAGG,
    RUN_PYTEST,
    Test,
)
from . import check_config
from .check_runtime import MODE_REQUIRE, ShellRunner, default_shell_runner, gate_workdir, with_mode
from .eval_score import (
    eval_arguments,
    evaluator_num_samples,
    hypothesis_threshold,
    judge_score,
    total_num_samples,
)
from .harness import disagg_driver, workload_io
from .verdict import GateResult, inspect_tree, lost_session, verdict_factory

GATE_NAME = "disagg"
#: Seconds the test may take: two engines to start and a benchmark to score.
DEFAULT_TIMEOUT_S = DEFAULT_DISAGG_TIMEOUT_S
#: The client of a deployment, run under the measured tree's interpreter.
DISAGG_DRIVER = Path(__file__).resolve().parent / "harness" / "disagg_driver.py"
#: A side's role in its servers' names, and as ``trtllm-serve --server_role`` takes it.
ROLES: tuple[str, ...] = ("ctx", "gen")
SERVER_ROLES = dict(zip(ROLES, ("context", "generation")))
#: The engine's role variable: ``trtllm-serve`` sets it in rank 0 alone; every rank reads it.
ENGINE_ROLE_ENV = "TRTLLM_DISAGG_ROLE"


@dataclass(frozen=True)
class Side:
    """One side of a stated deployment: its servers' ``--config``, how many, and their ranks."""

    role: str
    options: str
    instances: int = 1
    ranks: int = 1


@dataclass(frozen=True)
class Slot:
    """Where one server runs: its first node, how many, and its devices on each."""

    node: int
    nodes: int
    devices: tuple[int, ...]


def plan_layout(
    servers: Sequence[tuple[str, int]], per_node: int | None
) -> tuple[int, dict[str, Slot]]:
    """``(nodes, layout)`` of ``(name, ranks)`` servers, one device a rank, in order.

    A server shares a node when it fits what is left, else starts a fresh one; one wider than a
    node takes whole nodes (``ValueError`` otherwise). Without ``per_node``, one node.
    """
    per_node = per_node or sum(ranks for _, ranks in servers)
    node, used = 0, 0
    layout: dict[str, Slot] = {}
    for name, ranks in servers:
        if used and ranks > per_node - used:
            node, used = node + 1, 0
        if ranks <= per_node:
            layout[name] = Slot(node, 1, tuple(range(used, used + ranks)))
            used += ranks
        elif ranks % per_node:
            raise ValueError(
                f"`{name}` is one world of {ranks} ranks, and a node has {per_node} devices: a "
                f"world wider than a node takes whole nodes (a multiple of {per_node} ranks)"
            )
        else:
            whole = ranks // per_node
            layout[name] = Slot(node, whole, tuple(range(per_node)))
            node, used = node + whole - 1, per_node
        if used == per_node:
            node, used = node + 1, 0
    return node + (1 if used else 0), layout


@dataclass(frozen=True)
class DisaggSpec:
    """A stated deployment (``verification.disagg.<test>.deployment``), which the flow serves."""

    #: The stated deployment: its context side, then its generation side.
    sides: tuple[Side, ...] = ()
    #: The stated deployment's file for ``trtllm-serve disaggregated -c``.
    config: str = ""
    timeout: int = DEFAULT_TIMEOUT_S
    #: Environment the servers run under.
    env: Mapping[str, str] | None = None
    #: The devices one node of the run holds (``task_schema.gpus_per_node``); None unknown.
    node_gpus: int | None = None

    @classmethod
    def from_deployment(
        cls,
        deployment: Mapping[str, str],
        *,
        timeout: int = DEFAULT_TIMEOUT_S,
        env: Mapping[str, str] | None = None,
        node_gpus: int | None = None,
    ) -> "DisaggSpec | None":
        """Build a stated-deployment ``DisaggSpec`` from ``{config, context, generation}``."""
        config, *files = (deployment.get(key) for key in DEPLOYMENT_FILES)
        if not config or not all(files):
            return None
        fleets = check_config.load_llm_api_options(config)
        sides = []
        for role, key, path in zip(ROLES, DISAGG_SIDES, files):
            own = check_config.load_llm_api_options(path)
            ranks = int(own.get("tensor_parallel_size") or 1)
            ranks *= int(own.get("pipeline_parallel_size") or 1)
            instances = int((fleets.get(f"{key}_servers") or {}).get("num_instances") or 1)
            sides.append(Side(role, str(path), instances, ranks))
        return cls(
            sides=tuple(sides),
            config=str(config),
            timeout=int(timeout or DEFAULT_TIMEOUT_S),
            env={str(k): str(v) for k, v in (env or {}).items()},
            node_gpus=node_gpus,
        )

    @classmethod
    def from_test(cls, test: Test, task_data: Mapping[str, Any]) -> "DisaggSpec | None":
        """Build a ``DisaggSpec`` for a ``verification.Test`` carrying a ``deployment``."""
        if test.runner != RUN_DISAGG or not test.deployment:
            return None
        return cls.from_deployment(
            test.deployment,
            timeout=test.timeout,
            env=test.env,
            node_gpus=gpus_per_node(task_data),
        )

    def servers(self) -> list[tuple[str, int]]:
        """Each server of the stated deployment, context first: its name and ranks."""
        return [(f"{s.role}{i}", s.ranks) for s in self.sides for i in range(s.instances)]

    def placement(self) -> tuple[int, dict[str, Slot]]:
        """``(nodes, layout)`` of the stated deployment (:func:`plan_layout`)."""
        return plan_layout(self.servers(), self.node_gpus)

    def job_nodes(self) -> int:
        """The nodes the gate's job holds: the deployment's."""
        return self.placement()[0]

    def device_count(self) -> int | None:
        """The devices the gate's job asks one node for, a device a rank (``None``: whole nodes)."""
        return sum(ranks for _, ranks in self.servers()) if self.job_nodes() == 1 else None


def job_span(task_data: Mapping[str, Any], test: Test, engine_nodes: int) -> tuple[int, bool]:
    """``(nodes, lead)``: the nodes a check of ``test`` holds, and whether the lead runs it.

    The lead runs what starts a world across nodes: an engine wider than one
    (``engine_nodes``) or a deployment's servers; a per-node gang pytest
    (``test.gang_nodes > 1``) runs one process on each node.
    """
    if test.runner == RUN_DISAGG:
        spec = DisaggSpec.from_test(test, task_data)
        nodes = spec.job_nodes() if spec else 1
        return nodes, nodes > 1
    if test.runner == RUN_PYTEST and test.gang_nodes > 1:
        return test.gang_nodes, False
    return engine_nodes, engine_nodes > 1


# ------------------------------------------------------------ a stated deployment


def run_served_gate(
    environment: RunEnvironment,
    spec: DisaggSpec,
    *,
    task_data: Mapping[str, Any],
    workdir: str | Path,
    runner: ShellRunner,
    unit: str | None,
    member: str | None,
    test: Test | None = None,
) -> GateResult:
    """Serve the stated deployment; hold the test's benchmark through its proxy to its floor.

    The job's script starts each server as one world (a step across nodes, an engine's own
    launch on one), then the client (``steps.servers_script``).
    """
    from .accuracy import DEFAULT_BENCHMARK, lookup_reference_row

    _verdict = verdict_factory(inspect_tree(task_data))
    accuracy = dict(task_data.get(ACCURACY_FIELD) or {})
    benchmark = str(test.benchmarks[0] if test and test.benchmarks else DEFAULT_BENCHMARK)
    protocol = check_config.evaluator_kwargs(task_data, test.evaluator_kwargs if test else None)
    gate_name = test.gate if test is not None else GATE_NAME
    common: dict[str, Any] = dict(name=gate_name, member=member)
    try:  # before any load
        row = lookup_reference_row(
            task_data,
            unit or (test.feature if test else GATE_NAME),
            benchmark,
            deployment={"generation": spec.sides[-1].options},
        )
        reference = row.score
        nodes, layout = spec.placement()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return _verdict(passed=False, detail=f"nothing was loaded: {exc}", **common)
    repo = task_data["trtllm_repo_path"]
    task = BENCHMARKS[benchmark]
    effective_row = dict(row.entry)
    explicit_limit = protocol.get("num_samples")
    try:
        if explicit_limit is not None:
            if (
                isinstance(explicit_limit, bool)
                or not isinstance(explicit_limit, int)
                or explicit_limit < 1
            ):
                raise ValueError(f"num_samples must be a positive integer, got {explicit_limit!r}")
            effective_row["num_samples"] = total_num_samples(repo, task, explicit_limit)
        threshold = hypothesis_threshold(repo, task, reference, row=effective_row)
    except ValueError as exc:
        return _verdict(passed=False, detail=str(exc), **common)
    if threshold is None:
        return _verdict(
            passed=False, detail=f"missing hypothesis test constants for {task}", **common
        )
    if explicit_limit is None:
        try:
            protocol["num_samples"] = evaluator_num_samples(repo, task, threshold.samples)
        except ValueError as exc:
            return _verdict(passed=False, detail=str(exc), **common)
    arguments = eval_arguments(protocol)
    common["reference"] = reference
    model = str(task_data["checkpoint_path"])
    directory = gate_workdir(Path(workdir) / f"{gate_name}.{unit or 'unit'}.{member or 'member'}")
    env = with_mode(replace(environment, env={**environment.env, **(spec.env or {})}), MODE_REQUIRE)
    worlds = []
    for side in spec.sides:
        # The side's own file, with the gate's mode over it.
        options = directory / f"options.{side.role}.yaml"
        own = {**check_config.load_llm_api_options(side.options), "modeling_v2": MODE_REQUIRE}
        options.write_text(yaml.safe_dump(own, sort_keys=True), encoding="utf-8")
        role = SERVER_ROLES[side.role]
        for index in range(side.instances):
            name = f"{side.role}{index}"
            words = [
                *([LLMAPI_LAUNCH] if nodes > 1 and side.ranks > 1 else []),  # a step's ranks
                *("trtllm-serve", model, "--config", str(options)),
                *("--host", "0.0.0.0", "--port", "0"),  # nosec B104
                *("--report_addr", str(directory / f"address.{name}"), "--server_role", role),
            ]
            slot = layout[name]
            worlds.append(
                steps.World(name, side.ranks, slot.node, slot.nodes, slot.devices,
                            shlex.join(words), {ENGINE_ROLE_ENV: role})
            )  # fmt: skip
    where = [f"--dataset_path={accuracy['dataset_path']}"] if accuracy.get("dataset_path") else []
    client = shlex.join(
        [
            # Offline, as for `trtllm-eval` (`eval_harness_command`).
            *("env", "HF_DATASETS_OFFLINE=1", "HF_HUB_OFFLINE=1", env.python, str(DISAGG_DRIVER)),
            *("--directory", str(directory), "--config", spec.config, "--model", model),
            *("--servers", ",".join(w.name for w in worlds), "--timeout", str(spec.timeout)),
            *(benchmark, *where, *arguments),
        ]
    )
    launch = env.step if nodes > 1 else env.world
    script = steps.servers_script(launch, worlds, directory=directory, nodes=nodes, client=client)
    command = f"bash {shlex.quote(str(script))}"
    timeout = spec.timeout + disagg_driver.STOP_GRACE_S * (len(worlds) + 1)
    started = time.monotonic()
    result = runner(command, None, timeout)
    combined = result.stdout + result.stderr
    ran = dict(
        command=command,
        duration_s=time.monotonic() - started,
        stdout_tail="\n".join(combined.splitlines()[-40:]),
        **common,
    )
    if result.infrastructure:
        return _verdict(**lost_session(result), **ran)
    if result.timed_out:
        return _verdict(passed=False, detail=ended_early(result, timeout), **ran)
    session = (workload_io.parse_marked(combined, disagg_driver.SESSION_MARKER) or [{}])[-1]
    why = session.get("error") or f"the client exited {result.returncode}"
    if not session.get("started"):
        return _verdict(passed=False, detail=f"the deployment did not start: {why}", **ran)
    served = f"{len(worlds)} server(s) on {nodes} node(s) and their proxy came up"
    if result.returncode != 0:
        return _verdict(passed=False, detail=f"{served}; {benchmark} through it: {why}", **ran)
    said = f"{served}; {benchmark} through the proxy measured"
    measured, samples = session.get("score"), session.get("samples")
    if not isinstance(measured, (int, float)) or isinstance(measured, bool):
        return _verdict(passed=False, detail=f"{served}; {benchmark} returned no score", **ran)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        return _verdict(
            passed=False, detail=f"{served}; {benchmark} returned no sample count", **ran
        )
    if samples != threshold.samples:
        threshold = hypothesis_threshold(
            repo, task, reference, row={**effective_row, "num_samples": samples}
        )
    judged = judge_score(measured, threshold, benchmark=benchmark, said=said)
    return _verdict(**judged, **ran)


def run_disagg_gate(
    environment: RunEnvironment,
    *,
    task_data: Mapping[str, Any],
    workdir: str | Path,
    runner: ShellRunner = default_shell_runner,
    unit: str | None = None,
    member: str | None = None,
    spec: DisaggSpec | None = None,
    test: Test | None = None,
) -> GateResult:
    """Score a benchmark across the hop of the stated deployment."""
    _verdict = verdict_factory(inspect_tree(task_data))
    spec = spec or (DisaggSpec.from_test(test, task_data) if test is not None else None)
    environment = replace(environment, nodes=1)  # the gate places its own servers
    gate_name = test.gate if test is not None else GATE_NAME
    if spec is None or not spec.sides:
        return _verdict(
            name=gate_name,
            member=member,
            passed=False,
            detail="no disaggregated deployment stated: declare `deployment: {config, context, "
            "generation}` or a `pytest:` test under `verification.disagg`",
        )
    return run_served_gate(
        environment,
        spec,
        task_data=task_data,
        workdir=workdir,
        runner=runner,
        unit=unit,
        member=member,
        test=test,
    )


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GATE_NAME",
    "DisaggSpec",
    "job_span",
    "plan_layout",
    "run_disagg_gate",
]
