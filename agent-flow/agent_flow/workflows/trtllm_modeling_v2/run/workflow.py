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

import hashlib
import json
import os
import shutil
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Collection, Iterator, Mapping, Sequence

import yaml
from rich.markup import escape as escape_markup

from agent_flow import AgentLayer, AgentLayerConfig, BackendConfig
from agent_flow.agent_runtime import AgentConfig
from agent_flow.console import print_message
from agent_flow.logger import get_logger

from ..agents.prompts import DEFAULT_PROMPTS, PromptBundle
from ..agents.roles import PACKAGED_SKILLS_DIR, resolve_role_agents
from ..agents.turns import ActivitySink, InProcessTurnExecutor, TurnRequest
from ..checks import boot as boot_checks
from ..checks import check_runtime, e2e
from ..checks import verdict as check_result
from ..checks.eval_score import ACCURACY_CORE
from ..infra.compute.commands import CommandExecutor
from ..infra.compute.environment import RunEnvironment
from ..infra.files import write_text_atomic
from ..infra.git import CommitPolicy, git_output
from ..spec import verification as verification_mod
from ..spec.task_schema import load_and_validate_task_yaml, members_for, widest_world_size
from ..spec.variants import variants
from . import orchestrator as orchestrator_mod
from .execution.tasks import ExecutionStage
from .records import metrics as metrics_mod
from .records.journal import Journal
from .records.state import (
    STAGE_EXECUTION,
    STAGE_PREFLIGHT,
    STATE_FILENAME,
    WorkflowState,
    is_remediable,
    load_state,
    save_state,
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

#: Where nothing a gate runs or reads lives, so a change there leaves every
#: verdict standing: top-level directories by prefix, documentation anywhere
#: by suffix. The files a gate does read under them are kept (`gate_inputs`).
UNGATED_PREFIXES: tuple[str, ...] = ("tests/", "docs/", ".github/", "examples/")
UNGATED_SUFFIXES: tuple[str, ...] = (".md",)
#: Where the native libraries an engine loads are built: inside the checkout,
#: and ignored by git.
NATIVE_LIBRARY_DIRS: tuple[str, ...] = ("tensorrt_llm", "tensorrt_llm/libs")
#: The spec's blocks whose values may name a file a gate reads.
GATE_INPUT_BLOCKS: tuple[str, ...] = ("accuracy", "runtime", "variants", "environment")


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


def load_run_task(path: Path, workspace: Path) -> dict[str, Any]:
    """Resolve the same task defaults for graph runs and independent acceptance."""
    data = load_and_validate_task_yaml(path)
    check_runtime.default_triton_cache(data, workspace)
    return data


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
        self.workspace = Path(workspace).resolve()
        self.event_window_s = event_window_s
        #: Per worker thread: the worktree block its turns carry.
        self._tls = threading.local()
        self.task_path = self.workspace / "task.yaml"
        self.plan_path = self.workspace / "plan.md"
        self.vocabulary_path = self.workspace / "vocabulary.yaml"
        self.journal_path = self.workspace / "journal.md"
        self.host_facts_path = self.workspace / HOST_FACTS_FILENAME
        self.state_path = self.workspace / STATE_FILENAME

        self.max_parallel_tasks = max(1, max_parallel_tasks)
        self.revision_cap = max(1, revision_cap)
        self.max_attempts = max(1, max_attempts)
        self.dry_run = dry_run
        self._prompts_override = prompts

        # Injected so every stage is testable without a GPU, a cluster, or a
        # model. The defaults are the real ones.
        self._command_runner = command_runner
        # An explicit runner always wins; otherwise preflight resolves one from
        # the environment, and until then it is the plain shell.
        self._shell_runner_override = shell_runner
        # Questions about the checkout under test, asked on this host:
        # ``(repo, *args) -> stdout | None``. Never the gate runner; see
        # `_target_marker`.
        self._git = git_runner or git_output
        #: The cap on agents working at once, task turns and the planner's alike.
        self._worker_slots = threading.BoundedSemaphore(
            orchestrator_mod.worker_slots(self.max_parallel_tasks)
        )
        #: How a role turn runs: one agent CLI process per turn, here.
        self._turns = InProcessTurnExecutor(
            lambda r, activity: self._make_agent(r.role, r.system_prompt, activity),
            timeout_s=agent_turn_timeout,
        )
        #: Where this run's commands land. Resolved from the environment in
        #: `_run_preflight`, which is the first moment one exists; until
        #: then nothing has a command to run.
        self._command_executor: CommandExecutor | None = None
        self._shell_runner = shell_runner or check_runtime.default_shell_runner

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

        self.journal = Journal(path=self.journal_path)
        #: One milestone recorded at a time.
        self._milestone_lock = threading.Lock()
        self.gate_log = check_result.GateLog()
        #: Compiled at preflight; see `contract.py`.
        self._contract: contract_mod.Contract | None = None
        self._status: contract_mod.ContractStatus | None = None

        self.task_data: dict[str, Any] = {}
        self.environment: RunEnvironment | None = None
        self.prompts = prompts or DEFAULT_PROMPTS
        self._agent_configs: dict[str, AgentConfig] | None = None
        self._agent_config_lock = threading.Lock()
        # Set by ``_run_preflight``, which every path through ``run`` reaches
        # before anything reads it, a resume's included.
        self._preflight: Any = None
        # Backend kind -> the skills its sessions load besides the run's own (the user's),
        # which the agent probe reads and every role then runs without.
        self._foreign_skills: dict[str, tuple[str, ...]] = {}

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
        self._state = state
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
            self._checkpoint(state)

        if state.stage == STAGE_EXECUTION:
            self.journal.mark_started()
            execution = ExecutionStage(self)
            if execution.run_execution(state, log):
                self._close_run(state, log, verdict="delivered")
            return

        raise ValueError(f"unsupported workflow stage: {state.stage}")

    # --------------------------------------------------------- target identity

    def _target_marker(self) -> str:
        """A content fingerprint of the tree every check measures, or ``""``.

        Every check measures a snapshot of the commit the checkout is at
        (``run/workspace/snapshots.py``), so the fingerprint is of that commit's whole
        tree (git's blob ids), less what no gate runs or reads
        (`gate_relevant`) but for the files a gate does read there
        (`gate_inputs`), and the run's own workspace. The native libraries
        built into the checkout are outside git, so their sizes and
        modification times are part of it. Uncommitted changes are in no
        snapshot, so they leave the marker as it is.

        ``""`` means **not established**, and every caller reads it as
        "assume changed".
        """
        head = self._head()
        return self._commit_marker(head) if head else ""

    def _head(self) -> str:
        """The commit the checkout is at; ``""`` when git cannot say.

        Git is asked from this process, never through the gate runner: on a
        spool every command's output opens with a banner naming its job.
        """
        repo = str(self.task_data.get("trtllm_repo_path") or "")
        words = (self._git(repo, "rev-parse", "HEAD") or "").split() if repo else []
        return words[0] if words else ""

    def _commit_marker(
        self,
        head: str,
        reads: Collection[str] | None = None,
        *,
        libraries: Sequence[str] | None = None,
    ) -> str:
        """Commit ``head``'s marker, as :meth:`_target_marker` describes it.

        The native libraries are the checkout's: every snapshot links them
        in. ``""`` when git cannot list the commit.

        With ``reads``, the marker narrowed to what a check read: every Python
        file not in ``reads`` is left out, since the Python a check's processes
        imported is all the Python that ran, while a file of any other kind (a
        header, a config, a table) may be read by code no import names, so each
        stays in.
        """
        repo = str(self.task_data.get("trtllm_repo_path") or "")
        if not repo or not head:
            return ""
        wanted = None if reads is None else set(reads)
        policy = CommitPolicy.from_task(self.task_data, workspace=self.workspace)
        try:
            committed = self._committed_blobs(repo, head)
            if committed is None:
                return ""
            keep = self._gate_inputs(repo)
            blobs = {
                path: blob
                for path, blob in committed.items()
                if (wanted is None or not path.endswith(".py") or path in wanted)
                and gate_relevant(path, keep=keep, denied=policy.denied_paths)
            }
            if libraries is None:
                libraries = native_libraries(Path(repo))
        except (OSError, ValueError):
            # Unreadable, or a name git printed that is not text: unknown, not unchanged.
            return ""
        return fingerprint(blobs, libraries)

    def _narrowed(self, result: Any) -> tuple[str, str]:
        """What ``result`` read of the tree, as a verdict records it: its list's id and marker.

        The list is kept once under ``reads/<id>.json`` in the workspace. ``("", "")``
        when the result names no one commit it measured or did not say what it read.
        """
        reads = tuple(getattr(result, "reads", ()) or ())
        commits = {str(c) for c in getattr(result, "imported", ()) or ()}
        if not reads or len(commits) != 1 or getattr(result, "void", ""):
            return "", ""
        text = "\n".join(sorted(reads))
        ident = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        path = self.workspace / READS_DIRNAME / f"{ident}.json"
        try:
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                write_text_atomic(path, json.dumps(sorted(reads)))
        except OSError:
            return "", ""
        marker = self._commit_marker(commits.pop(), reads)
        return (ident, marker) if marker else ("", "")

    def _judge_digest(self, check: contract_mod.Check, commit: str | None = None) -> str:
        """Content digest of the extra-check files judging ``check`` at ``commit`` (or HEAD)."""
        if not check.extra_checks:
            return ""
        preflight = getattr(self, "_preflight", None)
        if preflight is None or not getattr(preflight, "target_rel", ""):
            return ""
        repo = str(self.task_data.get("trtllm_repo_path") or "")
        if not repo:
            return ""
        rev = commit or self._head() or None
        return e2e.extra_checks_digest(
            repo,
            preflight.family,
            preflight.target_rel,
            check.extra_checks,
            commit=rev,
            case=e2e.case_id(check.unit, check.gate, check.member),
        )

    def _verdict_holds(self, verdict: contract_mod.Verdict, workspace: Path | None = None) -> bool:
        """Whether ``verdict`` holds on the target as it is.

        What it read of the tree is unchanged: its narrowed marker (:meth:`_commit_marker`
        with ``reads``) on the checkout's ``HEAD`` is the one it recorded. ``workspace``
        holds the verdict's list of what it read: this run's by default, or the run that
        recorded it. Asked once per head, list, workspace and native build: a rebuild changes
        the marker without a commit.
        """
        head = self._head()
        if not head or not verdict.reads or not verdict.reads_marker:
            return False
        repo = str(self.task_data.get("trtllm_repo_path") or "")
        lists = (workspace or self.workspace) / READS_DIRNAME
        try:
            libraries = tuple(native_libraries(Path(repo))) if repo else ()
        except OSError:
            # A binding a rebuild removed while it was read: unknown, so the verdict does not hold.
            return False
        key = (head, verdict.reads, str(lists), libraries)
        cache = self.__dict__.setdefault("_narrowed_now", {})
        if key not in cache:
            try:
                reads = json.loads((lists / f"{verdict.reads}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                reads = None
            if len(cache) > 256:
                cache.clear()
            cache[key] = self._commit_marker(head, reads, libraries=libraries) if reads else ""
        return bool(cache[key]) and cache[key] == verdict.reads_marker

    def _committed_blobs(self, repo: str, head: str) -> dict[str, str] | None:
        """Every path in ``head``'s tree and its object id; the last head asked is kept."""
        cached = self.__dict__.get("_head_blobs")
        if cached is not None and cached[0] == (repo, head):
            return cached[1]
        listing = self._git(repo, "ls-tree", "-r", "-z", "--full-tree", head)
        if listing is None:
            return None
        blobs = tree_blobs(listing)
        self.__dict__["_head_blobs"] = ((repo, head), blobs)
        return blobs

    # ------------------------------------------------------------------ helpers

    def _gate_inputs(self, repo: str | Path) -> frozenset[str]:
        world = self.environment.world_size if self.environment else 1
        preflight = self._preflight
        target = (
            (preflight.family, preflight.target_rel) if preflight and preflight.target_rel else None
        )
        return gate_inputs(self.task_data, repo, world_size=world, target=target)

    def _uncommitted_gate_inputs(self, repo: str) -> list[str] | None:
        """The files a gate reads that the checkout holds uncommitted; ``None`` when git cannot say.

        No check measures them: a check measures a snapshot of a commit.
        """
        policy = CommitPolicy.from_task(self.task_data, workspace=self.workspace)
        pathspec = [*policy.allowed_paths] or ["."]
        pathspec += [f":(exclude){p}" for p in policy.denied_paths]
        dirt = self._git(
            repo, "status", "--porcelain", "-z", "--untracked-files=all", "--", *pathspec
        )
        if dirt is None:
            return None
        keep = self._gate_inputs(repo)
        return sorted(
            {
                path
                for path, _ in porcelain_paths(dirt)
                if gate_relevant(path, keep=keep, denied=policy.denied_paths)
            }
        )

    def _contract_status(self) -> contract_mod.ContractStatus:
        """Every verdict recorded against the contract, this process's and earlier ones'."""
        if self._status is None:
            self._status = contract_mod.ContractStatus.load(self.workspace)
        return self._status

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

        return self._new_state(source)

    def _new_state(self, source: Path) -> WorkflowState:
        if source.resolve() != self.task_path.resolve():
            # The resolved spec, not the user's file: defaults are filled in
            # so what the agents read on disk is fully explicit.
            self.task_path.write_text(
                yaml.safe_dump(self.task_data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        state = WorkflowState(task_path=str(self.task_path), starting_commit=self._head())
        self._checkpoint(state)
        return state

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

    def _milestone_commit(
        self,
        marker: str,
        evaluation: contract_mod.Evaluation,
        checks: Sequence[contract_mod.Check],
    ) -> str | None:
        """The commit that holds the state ``checks`` passed on (``marker``), or ``None``.

        The commit every one of them imported (:func:`~.contract.measured_commit`)
        when its marker is ``marker``: a milestone names what was measured, and
        the checkout moving on while the checks ran does not change that. Else
        the checkout's ``HEAD``, when it is still at that state. A check whose
        verdict names no commit leaves only the second.
        """
        repo = str(self.task_data.get("trtllm_repo_path") or "")
        if not repo or not marker:
            return None
        measured = contract_mod.measured_commit(
            contract_mod.ContractStatus.load(self.workspace), evaluation, checks, marker
        )
        if measured is not None and self._commit_marker(measured) == marker:
            return measured
        head = self._head()
        return head if head and self._commit_marker(head) == marker else None

    def _point_branch(self, suffix: str, sha: str, reason: str, unwritten: str = "") -> str:
        """Point ``<target branch>-<suffix>`` at ``sha``; the ref, or ``""`` when git refused.

        The target branch is the checkout's, or the run's own with ``HEAD``
        detached. A refusal is journaled under ``unwritten`` when it is given.
        """
        repo = str(self.task_data.get("trtllm_repo_path") or "")
        branch = (self._git(repo, "symbolic-ref", "--quiet", "--short", "HEAD") or "").strip()
        state = getattr(self, "_state", None)
        ref = f"{branch or getattr(state, 'branch', '') or 'trtllm-modeling-v2'}-{suffix}"
        if self._git(repo, "update-ref", "-m", reason, f"refs/heads/{ref}", sha) is not None:
            return ref
        if unwritten:
            self.journal.event(unwritten, f"refs/heads/{ref} at {sha[:10]}")
        return ""

    def _mark_correct(
        self, marker: str, evaluation: contract_mod.Evaluation
    ) -> contract_mod.Milestone | None:
        """Record the integrated commit once its final confirmation and delivery checks hold."""
        assert self._contract is not None
        return self._deliver_milestone(
            contract_mod.MILESTONE_CORRECTNESS,
            marker,
            evaluation,
            self._contract.required(),
            f"all {len(evaluation.passed)} required checks hold and the final tree is confirmed",
        )

    def _mark_bringup(
        self, marker: str, evaluation: contract_mod.Evaluation
    ) -> contract_mod.Milestone | None:
        """The bring-up checks have passed on the target (``marker``): name its commit, once.

        ``evaluation`` is the contract evaluated on ``marker``. The first time
        every check of :func:`~.contract.bringup_checks` has passed, the commit
        they measured, or the checkout's ``HEAD`` when they passed on different
        states of the target, gets the branch ``<target branch>-bringup``, the
        journal says ``BRINGUP DELIVERED <sha>`` with the time since the run
        opened, and the milestone is appended to ``correctness.jsonl``. Nothing
        is recorded, and ``None`` returned, once a bring-up or correctness
        milestone is, or when no commit is known to hold the state the checks
        measured.
        """
        contract = self._contract
        if contract is None or not marker or not contract_mod.bringup_holds(contract, evaluation):
            return None
        with self._milestone_lock:
            if (
                contract_mod.bringup_milestone(self.workspace) is not None
                or contract_mod.latest_milestone(self.workspace) is not None
            ):
                return None
            held = contract_mod.bringup_checks(contract)
            return self._deliver_milestone(
                contract_mod.MILESTONE_BRINGUP,
                marker,
                evaluation,
                held,
                f"{', '.join(c.key for c in held)} passed",
            )

    def _deliver_milestone(
        self,
        tier: str,
        marker: str,
        evaluation: contract_mod.Evaluation,
        checks: Sequence[contract_mod.Check],
        holds: str,
    ) -> contract_mod.Milestone | None:
        """Name the commit ``checks`` measured on ``marker``, point ``<branch>-<tier>`` at it, record it.

        The commit is the one the checks measured (``_milestone_commit``),
        whether or not the checkout has moved on since. The journal says
        ``<TIER> DELIVERED <sha>`` with the time since the run opened and
        ``holds``, what holds there. ``None`` when no commit is known to hold
        the state the checks measured.
        """
        sha = self._milestone_commit(marker, evaluation, checks)
        if sha is None:
            return None
        bringup = tier == contract_mod.MILESTONE_BRINGUP
        ref = self._point_branch(
            "bringup" if bringup else "correct",
            sha,
            "trtllm-modeling-v2: "
            + (
                "the first unit's bring-up checks passed at one member"
                if bringup
                else "every required check of the contract passed"
            ),
            unwritten=f"{'bring-up' if bringup else 'correctness'} ref not written",
        )
        opened = self.journal.opened_at()
        elapsed = time.time() - opened.timestamp() if opened is not None else None
        previous = None if bringup else contract_mod.latest_milestone(self.workspace)
        milestone = contract_mod.Milestone(
            sha=sha,
            marker=marker,
            ref=ref,
            at=time.time(),
            elapsed_s=elapsed,
            checks=len(checks),
            tier=tier,
        )
        contract_mod.record_milestone(self.workspace, milestone)
        parts = [
            f"{elapsed / 3600:.1f} h after the run started ({opened.isoformat()})"
            if opened is not None and elapsed is not None
            else "the journal does not say when the run started",
            holds,
        ]
        if ref:
            parts.append(f"branch `{ref}`")
        if previous is not None:
            parts.append(f"moved forward from {previous.sha[:10]}")
        detail = "; ".join(parts)
        label = "BRINGUP" if bringup else "CORRECTNESS"
        self.journal.event(f"{label} DELIVERED {sha}", detail)
        print_message(
            f"[bold green]✔ {label} DELIVERED {sha[:10]}: {escape_markup(detail)}[/bold green]",
            None,
        )
        return milestone

    def _checkpoint(self, state: WorkflowState) -> None:
        save_state(self.state_path, state)

    def _gate_env(self) -> RunEnvironment:
        """The environment a gate runs under: the run's, as preflight resolved it."""
        assert self.environment is not None, "preflight must run before any gate"
        return self.environment

    def _close_run(self, state: WorkflowState, log, *, verdict: str) -> None:
        state.done = True
        state.verdict = verdict
        self._checkpoint(state)
        report = metrics_mod.collect(self.workspace, opened=self.journal.opened_at())
        metrics = metrics_mod.write_report(self.workspace, report)
        states = report["cells"]["states"]
        uncovered = report["uncovered_features"]
        progress = "unknown (no compiled contract)"
        if states is not None:
            progress = ", ".join(f"{name}: {status}" for name, status in states.items()) or "none"
        bare = (", ".join(uncovered) or "none") if uncovered is not None else "unknown"
        history = []
        best = report["cells"]["best"]
        if best:
            ref = f" (branch `{best['ref']}`)" if best.get("ref") else ""
            history.append(f"- historical best: `{best['sha']}`{ref}")
        self.journal.close(
            summary="\n".join(
                [
                    f"- verdict: **{verdict}**",
                    f"- stage reached: `{state.stage}`",
                    f"- cells (latest required checks): {progress}",
                    f"- features with no required check: {bare}",
                    *history,
                    f"- metrics: `{metrics}`",
                    "",
                    "### Gates",
                    "",
                    "```",
                    self.gate_log.render() or "(none run)",
                    "```",
                ]
            )
        )
        print_message(
            f"[bold]run closed — verdict {verdict}[/bold]",
            log,
        )


# ----------------------------------------------------------- the target's fingerprint

#: Under the workspace: each list of files a verdict read of the tree (``_narrowed``).
READS_DIRNAME = "reads"


def gate_relevant(path: str, *, keep: Collection[str] = (), denied: Sequence[str] = ()) -> bool:
    """Whether a change to ``path``, relative to the checkout, can change what a gate measures.

    ``denied`` are the run's own paths (its workspace), never relevant;
    ``keep`` are files a gate reads where nothing else does
    (:func:`gate_inputs`), always relevant.
    """
    if path.startswith(tuple(denied)):
        return False
    if path in keep:
        return True
    return not (path.startswith(UNGATED_PREFIXES) or path.lower().endswith(UNGATED_SUFFIXES))


def gate_inputs(
    task_data: Mapping[str, Any],
    repo: str | Path,
    *,
    world_size: int = 1,
    target: tuple[str, str] | None = None,
) -> frozenset[str]:
    """The files a check reads whole under the ungated paths, relative to the checkout.

    The image a multimodal boot sends when the spec names none, and every file
    inside the checkout that a gate-facing block of the spec names
    (:data:`GATE_INPUT_BLOCKS`): an options file, a prompts file, an image, a
    script in a command, and the accuracy anchor tables; the file of each pytest
    test ``verification`` names; and what a test of datasets runs: the tree's
    runner, ``accuracy_core``, the benchmarks' references and the current target's
    generated e2e test, cases and extra checks (``checks/e2e.py``).
    """
    root = Path(repo)
    keep = {
        boot_checks.DEFAULT_BOOT_IMAGE,
        e2e.RUNNER_MODULE,
        e2e.SHARED_EXTRA_CHECKS,
        ACCURACY_CORE,
    }
    keep |= {f"{e2e.REFERENCES_DIR}/{name}.yaml" for name in verification_mod.BENCHMARKS}
    for block in GATE_INPUT_BLOCKS:
        for word in _path_words(task_data.get(block)):
            path = _in_checkout(word, root)
            if path is not None:
                keep.add(path)
    for (feature, _), entry in verification_mod.entries(task_data).items():
        nodes = entry.get("pytest")
        for node in [nodes] if isinstance(nodes, str) else nodes or ():
            test_file = (
                str(node).partition("::")[0].replace(verification_mod.FEATURE_PLACEHOLDER, feature)
            )
            paths = [test_file]
            if verification_mod.MEMBER_PLACEHOLDER in test_file:
                members = entry.get("members")
                if not members or members in ("all", ["all"]):
                    variant = variants(task_data).get(feature)
                    unit = (variant.get("unit") or "core") if variant is not None else feature
                    members = (variant or {}).get("members") or members_for(
                        task_data, unit, widest_world_size(task_data, world_size)
                    )
                paths = [
                    test_file.replace(verification_mod.MEMBER_PLACEHOLDER, member)
                    for member in ([members] if isinstance(members, str) else members)
                ]
            for name in paths:
                path = _in_checkout(name, root, must_exist=False)
                if path is not None:
                    keep.add(path)
        deployment = entry.get("deployment")
        if isinstance(deployment, Mapping):
            for word in deployment.values():
                path = _in_checkout(str(word), root, must_exist=False)
                if path is not None:
                    keep.add(path)
    if target:
        keep.update(e2e.generated_paths(*target), e2e.extra_check_files(*target))
    return frozenset(keep)


def _in_checkout(name: str, root: Path, *, must_exist: bool = True) -> str | None:
    """``name``, a path absolute or relative to ``root``, as a file in the checkout; else ``None``."""
    candidate = Path(name) if os.path.isabs(name) else root / name
    try:
        if not must_exist or candidate.is_file():
            return candidate.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        pass
    return None


def _path_words(value: Any) -> Iterator[str]:
    """Every word of every string in ``value`` that could name a checkout file."""
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _path_words(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _path_words(item)
    elif isinstance(value, str):
        for word in value.split():
            word = word.strip("'\"").rpartition("=")[2]
            if word:
                yield word


def tree_blobs(listing: str) -> dict[str, str]:
    """``{path: object id}`` from ``git ls-tree -r -z``."""
    blobs: dict[str, str] = {}
    for entry in listing.split("\0"):
        meta, tab, path = entry.partition("\t")
        fields = meta.split()
        if tab and len(fields) == 3:
            blobs[path] = fields[2]
    return blobs


def porcelain_paths(status: str) -> Iterator[tuple[str, str]]:
    """``(path, XY)`` for each entry of ``git status --porcelain -z``, a rename's source too."""
    fields = status.split("\0")
    index = 0
    while index < len(fields):
        entry = fields[index]
        index += 1
        if len(entry) < 4:
            continue
        code = entry[:2]
        yield entry[3:], code
        if "R" in code or "C" in code:
            # The source follows as a field of its own.
            if index < len(fields) and fields[index]:
                yield fields[index], code
            index += 1


#: Shared-library filename patterns hashed into a tree's fingerprint.
LIBRARY_PATTERNS: tuple[str, ...] = ("*.so", "*.so.*")


def native_libraries(repo: Path) -> list[str]:
    """Each native library built into the checkout: ``<path> <size> <mtime_ns>``, sorted."""
    found: set[str] = set()
    for directory in NATIVE_LIBRARY_DIRS:
        for pattern in LIBRARY_PATTERNS:
            for path in (repo / directory).glob(pattern):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                found.add(f"{path.relative_to(repo).as_posix()} {stat.st_size} {stat.st_mtime_ns}")
    # The generated Python bindings are ignored by Git and linked into each snapshot.
    for package in (repo / "tensorrt_llm/contracts").glob("**/_generated"):
        for source in package.rglob("*.py"):
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            found.add(f"{source.relative_to(repo)} {digest}")
    return sorted(found)


def fingerprint(blobs: Mapping[str, str], libraries: Sequence[str]) -> str:
    """The marker for a tree's ``{path: blob}`` and its native libraries."""
    digest = hashlib.sha1()
    for path in sorted(blobs):
        digest.update(os.fsencode(f"{path}\0{blobs[path]}\n"))
    for library in libraries:
        digest.update(os.fsencode(f"native\0{library}\n"))
    return f"tree:{digest.hexdigest()[:24]}"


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
