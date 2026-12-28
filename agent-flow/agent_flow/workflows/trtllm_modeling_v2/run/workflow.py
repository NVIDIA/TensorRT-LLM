# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The trtllm-modeling-v2 workflow: the run's lifecycle.

Phase ordering, check sequencing and disk verification are control flow, so
they live in code; judgement -- how to derive a forward, what to build next
-- is the agents'. This module owns init, run, resume, checkpoint, turn
dispatch and close:

1. ``preflight`` -- Python, plus one probe turn per agent configuration.
   A broken host fails here.
2. ``execution`` -- the planner's task graph, driven until the contract holds
   (``run/execution/tasks.py``, ``orchestrator.py``), then delivery. The
   run ends there: performance work is not the flow's.

Every stage checkpoints before advancing, so a crash resumes where it was.
"""

from __future__ import annotations

import shutil
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import yaml

from agent_flow import AgentLayer, AgentLayerConfig, BackendConfig
from agent_flow.agent_runtime import AgentConfig
from agent_flow.console import print_message
from agent_flow.logger import get_logger

from ..agents.prompts import DEFAULT_PROMPTS, PromptBundle
from ..agents.roles import PACKAGED_SKILLS_DIR, resolve_role_agents
from ..agents.turns import ActivitySink, InProcessTurnExecutor, TurnRequest
from . import orchestrator as orchestrator_mod
from .context import (
    GATE_INPUT_BLOCKS,
    NATIVE_LIBRARY_DIRS,
    UNGATED_PREFIXES,
    UNGATED_SUFFIXES,
    VerificationContext,
    fingerprint,
    gate_inputs,
    gate_relevant,
    load_run_task,
    native_libraries,
    porcelain_paths,
    tree_blobs,
)
from .execution.tasks import ExecutionStage
from .records.state import (
    STAGE_EXECUTION,
    STAGE_PREFLIGHT,
    WorkflowState,
    is_remediable,
    load_state,
)
from .startup import bootstrap
from .startup.bootstrap import HOST_FACTS_FILENAME, TROUBLESHOOTING_HINT
from .validation import contract as contract_mod
from .validation.completion import JUDGE_EDITS_FILENAME

#: How many tasks run at once: the CLI's --max-parallel-tasks default.
DEFAULT_MAX_PARALLEL_TASKS = orchestrator_mod.DEFAULT_MAX_PARALLEL_TASKS
#: How many graph revisions without progress (a task done, a change landed, a check
#: turning green) end the run.
DEFAULT_REVISION_CAP = 6
#: How many worker runs one task gets: the CLI's --max-attempts default.
DEFAULT_MAX_ATTEMPTS = orchestrator_mod.graph_mod.MAX_ATTEMPTS
#: While tasks, checks or a planner turn are in flight, how long a task that finished
#: with its checks green waits to reach the planner with the events after it. A
#: failure, a worker's report, an operator's message sent ``--now``, a failed re-check, or nothing
#: left to run or start wakes the planner at once.
DEFAULT_EVENT_WINDOW_S = 900.0
#: Where the run's skills go under the workspace, each agent session's cwd:
#: Claude Code reads `.claude/skills`, Codex `.agents/skills`.
SKILL_DIRS: tuple[str, ...] = (".claude/skills", ".agents/skills")


def _same_tree(a: Path, b: Path) -> bool:
    """Whether directory ``b`` holds exactly ``a``'s files with the same bytes."""
    import filecmp

    if not b.is_dir():
        return False
    files_a = sorted(
        p.relative_to(a) for p in a.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    files_b = sorted(
        p.relative_to(b) for p in b.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    return files_a == files_b and all(filecmp.cmp(a / f, b / f, shallow=False) for f in files_a)


class TrtllmModelingV2Workflow:
    """Drive one checkpoint to a gated modeling_v2 target."""

    def __init__(
        self,
        workspace: Path,
        *,
        max_parallel_tasks: int = DEFAULT_MAX_PARALLEL_TASKS,
        revision_cap: int = DEFAULT_REVISION_CAP,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clean: bool = False,
        dry_run: bool = False,
        prompts: PromptBundle | None = None,
        command_runner: Any | None = None,
        shell_runner: Any | None = None,
        git_runner: Any | None = None,
        agent_turn_timeout: float | None = None,
        event_window_s: float = DEFAULT_EVENT_WINDOW_S,
    ) -> None:
        #: What the run verifies against: workspace, task, environment, contract, records.
        self.ctx = VerificationContext(
            workspace,
            dry_run=dry_run,
            command_runner=command_runner,
            shell_runner=shell_runner,
            git_runner=git_runner,
        )
        self.event_window_s = event_window_s
        #: Per worker thread: the worktree block its turns carry.
        self._tls = threading.local()
        self.plan_path = self.workspace / "plan.md"
        self.vocabulary_path = self.workspace / "vocabulary.yaml"
        self.host_facts_path = self.workspace / HOST_FACTS_FILENAME

        self.max_parallel_tasks = max(1, max_parallel_tasks)
        self.revision_cap = max(1, revision_cap)
        self.max_attempts = max(1, max_attempts)
        self._prompts_override = prompts
        #: The cap on agents working at once, task turns and the planner's alike.
        self._worker_slots = threading.BoundedSemaphore(
            orchestrator_mod.worker_slots(self.max_parallel_tasks)
        )
        #: How a role turn runs: one agent CLI process per turn, here.
        self._turns = InProcessTurnExecutor(
            lambda r, activity: self._make_agent(r.role, r.system_prompt, activity),
            timeout_s=agent_turn_timeout,
        )

        self.workspace.mkdir(parents=True, exist_ok=True)
        if clean:
            for path in (
                self.state_path,
                self.plan_path,
                self.vocabulary_path,
                self.journal_path,
                # This run's context, not the operator's notes: the facts are
                # re-seeded by the next preflight.
                self.host_facts_path,
            ):
                path.unlink(missing_ok=True)
            shutil.rmtree(self.workspace / "reports", ignore_errors=True)
            for name in (
                "graph.yaml",
                "graph.proposed.yaml",
                contract_mod.STATUS_FILENAME,
                JUDGE_EDITS_FILENAME,
            ):
                (self.workspace / name).unlink(missing_ok=True)

        self.resume = self.state_path.is_file()
        self.prompts = prompts or DEFAULT_PROMPTS
        self._agent_configs: dict[str, AgentConfig] | None = None
        self._agent_config_lock = threading.Lock()
        # Backend kind -> the skills its sessions load besides the run's own (the user's),
        # which the agent probe reads and every role then runs without.
        self._foreign_skills: dict[str, tuple[str, ...]] = {}

    # The verification state is the context's: the run reads and writes it through the workflow
    # too, and so does the graph code that holds the workflow.
    def __getattr__(self, name: str) -> Any:
        """The context's members, for what runs the graph with the workflow in hand."""
        if name == "ctx":
            raise AttributeError(name)
        return getattr(self.ctx, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name != "ctx" and "ctx" in self.__dict__ and hasattr(self.ctx, name):
            setattr(self.ctx, name, value)
        else:
            super().__setattr__(name, value)

    # ----------------------------------------------------------------- agents

    def _role_agents(self) -> dict[str, AgentConfig]:
        """Pin role configuration once, shared by probes and every task turn."""
        with self._agent_config_lock:
            if self._agent_configs is None:
                self._agent_configs = resolve_role_agents(self.task_data)
            return self._agent_configs

    def _make_agent(
        self, name: str, system_prompt: str, activity: ActivitySink | None = None
    ) -> AgentLayer:
        agent = self._role_agents()[name]
        return AgentLayer(
            AgentLayerConfig(
                name=name,
                system_prompt=system_prompt,
                on_activity=activity,
                backend=BackendConfig(
                    kind=agent.backend,
                    model=agent.model,
                    reasoning_effort=agent.reasoning_effort,
                    extra_mcp_servers=agent.extra_mcp_servers,
                    # The workspace is the session cwd so the run's own
                    # materialized skills are the ones the agent discovers,
                    # rather than whatever happens to be configured in the
                    # repository it is editing. The user's own skills and
                    # plugins stay out: no role is briefed on them, and an
                    # unattended session should not reach Slack or mail.
                    cwd=self.workspace,
                    writable_roots=self._writable_roots(),
                    disabled_skills=self._foreign_skills.get(agent.backend, ()),
                    plugins=False,
                ),
            )
        )

    def _writable_roots(self) -> tuple[str, ...]:
        """What a role writes outside the workspace: the checkout and the run's spools.

        A task's worktree commits into the checkout's ``.git``, and its work is
        submitted to the spools.
        """
        roots = [self.task_data.get("trtllm_repo_path")]
        if self.environment is not None:
            env = self.environment
            roots += [env.spool, *(session.spool for session in env.sessions)]
        return tuple(dict.fromkeys(str(root) for root in roots if root and Path(root).is_dir()))

    def _run_turn(
        self,
        role: str,
        what: str,
        prompt: str,
        *,
        decision_file: Path,
        work: str,
    ) -> str:
        """Run the role with the task and its current worktree, under the agent cap."""
        agent = self._role_agents()[role]
        block = getattr(self._tls, "worktree", "")
        if block:
            prompt = f"{prompt}\n\n{block}\n"
        request = TurnRequest(
            role=role,
            what=what,
            prompt=prompt,
            system_prompt=getattr(self.prompts, role, ""),
            backend=agent.backend,
            model=agent.model,
            reasoning_effort=agent.reasoning_effort,
            decision_file=str(decision_file),
            work=work,
        )
        # The single planner has its own slot, except in a one-slot run.
        with (
            nullcontext()
            if role == "planner" and self.max_parallel_tasks > 1
            else self._worker_slots
        ):
            return self._turns.run(request)

    def _context_block(self) -> str:
        """The host facts every dispatch carries, by reference: a fact one turn appends reaches the next."""
        if not self.host_facts_path.is_file():
            return ""
        return (
            f"## Host facts\n\n"
            f"Read `{self.host_facts_path}` before you debug anything about this "
            f"machine. It carries what this host does differently — `pytest`'s exit "
            f"code, the `TMPDIR` bound, the launch rules, which errors are noise. If "
            f"you learn a new one, append it under `## Learned during this run`."
        )

    def _materialize_skills(self) -> Path:
        """Copy the packaged skills into this run's workspace, where every backend finds them.

        Claude Code reads `.claude/skills`, Codex `.agents/skills`; both are the
        session's cwd-relative skill directories. Returns the first.
        """
        source = PACKAGED_SKILLS_DIR
        destinations = [self.workspace / name for name in SKILL_DIRS]
        if not source.is_dir():
            return destinations[0]
        for destination in destinations:
            destination.mkdir(parents=True, exist_ok=True)
            for skill_dir in sorted(p for p in source.iterdir() if p.is_dir()):
                target = destination / skill_dir.name
                if _same_tree(skill_dir, target):
                    # A resumed run: the copy is current, and the directory may be read-only
                    # to this process (a sandbox protects `.claude/skills`).
                    continue
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(skill_dir, target)
        return destinations[0]

    # ------------------------------------------------------------ orchestration

    def run(self, task: str | Path) -> None:
        log = get_logger().console
        state = self._init_state(task, log)
        if state is None:
            return
        self._role_agents()

        try:
            self._run_stages(state, log)
        except KeyboardInterrupt:
            print_message(
                "[bold yellow]⚠ interrupted — re-run the same command to continue "
                "from the last checkpoint, or pass --clean to start fresh"
                "[/bold yellow]",
                log,
            )
            self.journal.event("run interrupted", f"stage={state.stage}")
            raise

    def _run_stages(self, state: WorkflowState, log) -> None:
        """Preflight, then the stage the run is at, to its close."""
        self.ctx.state = state
        # Resumed stages need the same resolved environment as new runs.
        if not bootstrap._run_preflight(self, state, log):
            return
        if self.dry_run:
            print_message(
                "[bold cyan]→ --dry-run: preflight passed; stopping before execution.[/bold cyan]",
                log,
            )
            return
        if state.stage == STAGE_PREFLIGHT:
            state.stage = STAGE_EXECUTION
            self.ctx.checkpoint(state)

        if state.stage == STAGE_EXECUTION:
            self.journal.mark_started()
            execution = ExecutionStage(self)
            if execution.run_execution(state, log):
                self.ctx.close_run(state, log, verdict="delivered")
            return

        raise ValueError(f"unsupported workflow stage: {state.stage}")

    def _init_state(self, task: str | Path, log) -> WorkflowState | None:
        source = Path(task)
        if not source.is_file():
            raise FileNotFoundError(f"--task must be a path to an existing YAML file; got {source}")
        self.task_data = load_run_task(source, self.workspace)

        if self.resume:
            state = load_state(self.state_path)
            if state.done and is_remediable(state.verdict):
                # The run closed on something the operator fixes outside it,
                # and re-running its own checks is the only way to see the fix.
                print_message(
                    f"[bold cyan]→ re-entering stage '{state.stage}': the run closed "
                    f"'{state.verdict}', which names a repair made outside it[/bold cyan]",
                    log,
                )
                self.journal.event("re-entered a closed run", f"verdict={state.verdict}")
                state.done = False
                state.verdict = ""
            elif state.done:
                print_message(
                    "[bold green]✔ this run already completed; pass --clean to start "
                    "over.[/bold green]",
                    log,
                )
                return None
            print_message(f"[bold cyan]→ resuming at stage '{state.stage}'[/bold cyan]", log)
            self._refresh_workspace_spec(source, log)
            return state

        return self.ctx.new_state(source)

    def _refresh_workspace_spec(self, source: Path, log) -> None:
        """Keep the workspace ``task.yaml``, which the agents read, identical to the spec the gates use.

        ``_init_state`` re-reads and resolves the operator's file on **every** run.
        """
        if source.resolve() == self.task_path.resolve():
            return
        resolved = yaml.safe_dump(self.task_data, sort_keys=False, allow_unicode=True)
        if self.task_path.is_file() and self.task_path.read_text(encoding="utf-8") == resolved:
            return
        self.task_path.write_text(resolved, encoding="utf-8")
        print_message(
            f"[bold cyan]→ refreshed the workspace spec from {source}; it had drifted "
            f"from the file this run was given[/bold cyan]",
            log,
        )


__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_PARALLEL_TASKS",
    "DEFAULT_REVISION_CAP",
    "GATE_INPUT_BLOCKS",
    "HOST_FACTS_FILENAME",
    "NATIVE_LIBRARY_DIRS",
    "SKILL_DIRS",
    "TROUBLESHOOTING_HINT",
    "UNGATED_PREFIXES",
    "UNGATED_SUFFIXES",
    "TrtllmModelingV2Workflow",
    "fingerprint",
    "gate_inputs",
    "gate_relevant",
    "load_run_task",
    "native_libraries",
    "porcelain_paths",
    "tree_blobs",
]
