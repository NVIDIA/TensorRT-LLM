# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller-side check launch protocol, driver workloads and tuning isolation."""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping

from ..infra.compute import ledger
from ..infra.compute.commands import CommandResult, CommandSpec, LocalCommandExecutor
from ..infra.compute.environment import RunEnvironment

# A served engine that needs longer than this to answer is not starting.
BOOT_TIMEOUT_S = 1800


MODELING_V2_ENV = "TRTLLM_MODELING_V2"


MODE_REQUIRE = "require"


#: Turns on each target's first-forward step-contract check
#: (each target's ``_check_step_contract``, which calls its ``step_args``):
#: a renamed metadata field then fails the gate loudly instead of computing a
#: wrong answer. Off in a served engine; every gate run sets it, as
#: the in-tree modeling_v2 accuracy tests do.
STEP_CONTRACT_ENV = "TRTLLM_MODELING_V2_VALIDATE"


ShellRunner = Callable[[str, Mapping[str, str] | None, int], CommandResult]


_LOCAL_EXECUTOR = LocalCommandExecutor()


def default_shell_runner(
    command: str,
    env: Mapping[str, str] | None = None,
    timeout: int = BOOT_TIMEOUT_S,
) -> CommandResult:
    """Run a shell command on this host, including the task's launch prefix."""
    return _LOCAL_EXECUTOR.execute(CommandSpec(argv=command, env=env, timeout_s=timeout))


#: Put first on every engine gate's ``PYTHONPATH``: its ``sitecustomize`` has
#: each process write which of the tree's modules it imported.
RANK_HOOK_DIR = Path(__file__).resolve().parent / "harness" / "rankhook"


def with_mode(environment: RunEnvironment, mode: str) -> RunEnvironment:
    """Return a copy of ``environment`` with the modeling_v2 switch set.

    Exported into the launch prefix, not into this process: worker ranks
    receive the environment as it stood when MPI initialized. The same prefix
    puts :data:`RANK_HOOK_DIR` first on ``PYTHONPATH``.
    """
    python_path = [str(RANK_HOOK_DIR)]
    if environment.env.get("PYTHONPATH"):
        python_path.append(str(environment.env["PYTHONPATH"]))
    return replace(
        environment,
        env={
            **environment.env,
            MODELING_V2_ENV: mode,
            STEP_CONTRACT_ENV: "1",
            "PYTHONPATH": os.pathsep.join(python_path),
        },
    )


# One file per worker on the shared filesystem, including when pytest captures its output.
MODEL_CORES_ENV = "MV2FLOW_MODEL_CORES"


def observe_model_cores(directory: Path) -> Path:
    """Allocate a fresh report directory for one model launch.

    Under an acceptance's job ledger it is named by the ledger: a restart that reattaches
    to the launch's job reads the records that job left there.
    """
    fixed = ledger.name(12)
    if fixed is None:
        return Path(tempfile.mkdtemp(dir=directory, prefix="model-cores."))
    path = Path(directory) / f"model-cores.{fixed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_model_cores(directory: Path, target_rel: str, ranks: int) -> tuple[bool, str]:
    """Check the primary model each rank actually built against the target package."""
    package = target_rel.strip("/").replace("/", ".")
    seen: set[int] = set()
    classes: set[str] = set()
    try:
        for path in directory.glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                seen.add(int(record["rank"]))
                classes.add(str(record["class"]))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return False, f"cannot read ModelCore evidence in {directory}: {exc}"
    if seen != set(range(ranks)) or not all(cls.startswith(package + ".") for cls in classes):
        return False, (
            f"expected {package} on ranks 0..{ranks - 1}; "
            f"observed {', '.join(sorted(classes)) or 'no ModelCore'} on ranks {sorted(seen)}"
        )
    return True, f"loaded {', '.join(sorted(classes))} on all {ranks} rank(s)"


def gate_workdir(workdir: str | Path) -> Path:
    """``workdir``, resolved and made: where a gate writes the files its job reads.

    Resolved so commands that ``cd`` into a pytest root still read and write
    the same path. On the shared filesystem when the job runs on another host;
    the workflow passes ``<workspace>/gates/<unit>``.
    """
    directory = Path(workdir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


TRITON_CACHE_DIR_ENV = "TRITON_CACHE_DIR"


#: The run's own Triton cache, under its workspace, when the task names none.
RUN_TRITON_CACHE_DIRNAME = "triton-cache"


def default_triton_cache(task_data: dict[str, Any], workspace: str | Path) -> None:
    """Point ``environment.env``'s ``TRITON_CACHE_DIR`` at node-local ``TMPDIR`` or workspace, unless set.

    Triton otherwise caches under the user's home, which every run on the
    host shares.
    """
    block = task_data.setdefault("environment", {})
    env = block.get("env")
    if env is None:
        env = block["env"] = {}
    tmpdir = str(env.get("TMPDIR") or "").strip()
    default_root = (
        os.path.join(tmpdir, RUN_TRITON_CACHE_DIRNAME)
        if tmpdir
        else str(Path(workspace).resolve() / RUN_TRITON_CACHE_DIRNAME)
    )
    env.setdefault(TRITON_CACHE_DIR_ENV, default_root)


def in_tree(runner: Callable[..., Any], tree: Path | None) -> Callable[..., Any]:
    """Run every command from inside ``tree``, with it first on ``PYTHONPATH``.

    An MPI worker resolves ``tensorrt_llm`` from its working directory ahead
    of ``PYTHONPATH``, and a script's own directory leads its ``sys.path``, so
    both are set. The tree goes ahead of what the command inherits: a
    session's resolve hook is on it.
    """
    if tree is None:
        return runner
    root = shlex.quote(str(Path(tree).resolve()))
    prefix = f'cd {root} && export PYTHONPATH={root}"${{PYTHONPATH:+:$PYTHONPATH}}" && '

    def run(command: str, env: Mapping[str, str] | None = None, timeout: int = 1800):
        return runner(prefix + command, env, timeout)

    return run


__all__ = [
    "in_tree",
    "BOOT_TIMEOUT_S",
    "MODELING_V2_ENV",
    "MODE_REQUIRE",
    "RANK_HOOK_DIR",
    "RUN_TRITON_CACHE_DIRNAME",
    "STEP_CONTRACT_ENV",
    "ShellRunner",
    "TRITON_CACHE_DIR_ENV",
    "default_shell_runner",
    "default_triton_cache",
    "gate_workdir",
    "with_mode",
]
