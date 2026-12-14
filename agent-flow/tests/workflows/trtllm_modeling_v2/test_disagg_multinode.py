# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A member wider than a node and a stated disaggregated deployment: what a gate writes and judges, and the lead."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2.checks import (
    check_runtime,
    disagg,
    e2e,
    eval_score,
    pytest_node,
    serve,
    user_tests,
)
from agent_flow.workflows.trtllm_modeling_v2.infra.compute import placement, provenance, sessions
from agent_flow.workflows.trtllm_modeling_v2.infra.compute import scheduler as sched
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import (
    NODE_TRITON_CACHE,
    resolve_environment,
)
from agent_flow.workflows.trtllm_modeling_v2.run.startup import datasets, preflight
from agent_flow.workflows.trtllm_modeling_v2.run.validation import contract as contract_mod
from agent_flow.workflows.trtllm_modeling_v2.run.validation.check_runner import CheckRunner
from agent_flow.workflows.trtllm_modeling_v2.spec import task_schema, verification

ALLOCATION = "4242"
A, B = "nodeA", "nodeB"
#: What a deployment's client says once its servers and their proxy are up.
UP = disagg.disagg_driver.SESSION_MARKER + ' {"started": true}\n'


def _measurement(score: float, samples: int = 1319) -> str:
    return (
        disagg.disagg_driver.SESSION_MARKER
        + " "
        + json.dumps({"started": True, "score": score, "samples": samples})
        + "\n"
    )


#: A step of one task on a job's first node: a deployment's client, a wide member's driver.
ONE = '--mpi=none --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --ntasks-per-node=1 --nodelist="${HOSTS[0]}"'


def _deployment(directory, ctx=(2, 2), gen=(4, 1), **said):
    """``accuracy.disagg`` as the tree's three files. A side: (a server's ranks, its servers)."""
    fleets = zip(("context_servers", "generation_servers"), (ctx[1], gen[1]))
    proxy = {"max_retries": 2, **{side: {"num_instances": count} for side, count in fleets}}
    own = {"tensor_parallel_size": gen[0], "moe_expert_parallel_size": gen[0]}
    directory.mkdir(parents=True, exist_ok=True)
    paths = {key: directory / f"{key}.yaml" for key in task_schema.DEPLOYMENT_FILES}
    for path, content in zip(paths.values(), (proxy, {"tensor_parallel_size": ctx[0]}, own)):
        path.write_text(yaml.safe_dump(content))
    return {**{key: str(path) for key, path in paths.items()}, **said}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A tree, a checkpoint and its anchor, and the task of a session of two nodes of four."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    (tmp_path / "tree").mkdir()
    (tmp_path / "org" / "model").mkdir(parents=True)
    (tmp_path / "reference.yaml").write_text(yaml.safe_dump({"org/model": [{"accuracy": 41.77}]}))
    # The test constants the served score is held by, as the tree's accuracy_core states them.
    core = tmp_path / "tree" / eval_score.ACCURACY_CORE
    core.parent.mkdir(parents=True)
    core.write_text(
        "class GSM8K:\n    ALPHA = 0.05\n    SIGMA = 50\n    NUM_SAMPLES = 1319\n\n\n"
        "class MMLU:\n    ALPHA = 0.05\n    SIGMA = 50\n    NUM_SAMPLES = 4096\n"
    )
    spool = str(tmp_path / "spool")
    gates = {"name": "gates", "spool": spool, "nodes": 2, "setup": ["export FROM_SESSION=entry"]}
    return {
        "checkpoint_path": str(tmp_path / "org" / "model"),
        "trtllm_repo_path": str(tmp_path / "tree"),
        "parallel": "unified",
        "members": ["tep4"],
        "features": ["disagg"],
        "environment": {
            "kind": "session_spool",
            "python": sys.executable,
            "spool": spool,
            "gpus_per_node": 4,
            "env": {"TMPDIR": str(tmp_path / "node-tmp")},
            "step_args": ["--container-name=mv2flow"],
            "sessions": [gates],
        },
        "accuracy": {
            "reference_yaml": str(tmp_path / "reference.yaml"),
        },
        "verification": {
            "disagg": {
                "e2e": {
                    "deployment": _deployment(tmp_path / "stated"),
                    "env": {"UCX_TLS": "^cuda_ipc"},
                    "timeout": 120,
                }
            }
        },
    }


def test_a_served_score_is_held_to_the_threshold_the_trees_e2e_test_uses(site):
    # In a tree whose accuracy_core states GSM8K's test: alpha 0.05, sigma 50, 1319 samples.
    threshold = eval_score.hypothesis_threshold(site["trtllm_repo_path"], "GSM8K", 89.84)
    assert round(threshold.value, 2) == 86.64 and threshold.samples == 1319
    assert eval_score.judge_score(87.5, threshold)["passed"]
    assert not eval_score.judge_score(86.0, threshold)["passed"]
    # A benchmark whose constants the tree does not state has no threshold, and does not pass.
    assert eval_score.hypothesis_threshold(site["trtllm_repo_path"], "Unknown", 50.0) is None
    missing = eval_score.judge_score(99.0, None, benchmark="x")
    assert (
        not missing["passed"] and "states no hypothesis test constants for x" in missing["detail"]
    )
    # The real tree's GSM8K, where this checkout has it, gives the number CI holds the row to.
    real = Path(__file__).resolve().parents[4]
    if (real / eval_score.ACCURACY_CORE).is_file():
        assert round(eval_score.hypothesis_threshold(real, "GSM8K", 89.84).value, 2) == 86.64


def _scheduler(spool, host, *, lead=False, allocation=ALLOCATION) -> sched.Scheduler:
    """A watcher (or the lead) of ``spool`` on ``host``, in one allocation, its devices clean."""
    environ = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PMI"))}
    environ.update(SLURM_JOB_ID=allocation, SLURM_PROCID="0", SLURM_STEP_ID="0")
    devices = () if lead else ("0", "1", "2", "3")
    made = sched.Scheduler(
        spool,
        sched.SchedulerConfig(devices=devices, leftover_grace_s=0.0, lead=lead),
        environ=environ,
        watcher_id=f"{host}-lead" if lead else f"{host}-w",
    )
    made.host = host
    made.device_memory_mib = lambda: {device: 0 for device in devices}
    made.heartbeat()
    return made


def _answers(stdout="", returncode=0):
    """A gate's runner that runs nothing: the job answers ``stdout`` and ends with ``returncode``."""
    return lambda command, env=None, timeout=0: CommandResult(returncode=returncode, stdout=stdout)


def _lines(directory):
    """The line of each server in the script a gate wrote, then its client's."""
    script = (directory / "servers.sh").read_text().splitlines()
    return [*(line for line in script if line.startswith("{ ")), script[script.index("rc=$?") - 1]]


def _client_protocol(client):
    """The protocol a client line hands the driver (``--protocol``), and the benchmark after it."""
    start = client.index("{", client.index("--protocol "))
    protocol, end = json.JSONDecoder().raw_decode(client, start)
    benchmark = re.match(r"[\'\"]*\s+(\w+)", client[end:])
    assert benchmark, client
    return protocol, benchmark.group(1)


def _disagg_test(task, name="e2e", world=4):
    return next(
        t for t in contract_mod.run_tests(task, world) if t.feature == "disagg" and t.name == name
    )


def test_the_client_gives_each_option_of_the_protocol_as_its_command_declares_it():
    click = pytest.importorskip("click")
    drv = disagg.disagg_driver

    # The kinds of boolean `trtllm-eval` commands declare: LongBenchV1's `--apply_chat_template`
    # takes a value, LongBenchV2's is a flag that defaults true, most are flags that default false.
    @click.command("bench")
    @click.option("--dataset_path", type=str, default=None)
    @click.option("--num_samples", type=int, default=None)
    @click.option("--apply_chat_template", type=click.BOOL, default=True)
    @click.option("--templated", is_flag=True, default=True)
    @click.option("--cot", is_flag=True, default=False)
    @click.option(
        "--chat_template_kwargs",
        type=str,
        default=None,
        callback=lambda ctx, param, value: json.loads(value) if value else None,
    )
    def bench(**kwargs):
        return kwargs

    def parsed(protocol):
        given, defaults = drv.eval_arguments(bench, protocol)
        return bench.main(
            args=["--dataset_path=/d", *given], standalone_mode=False, default_map=defaults or None
        )

    assert (parsed({})["apply_chat_template"], parsed({})["templated"], parsed({})["cot"]) == (
        True,
        True,
        False,
    )
    for value in (True, False):
        got = parsed(
            {
                "apply_chat_template": value,
                "templated": value,
                "cot": value,
                "num_samples": 7,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        assert (got["apply_chat_template"], got["templated"], got["cot"]) == (value,) * 3
        assert got["num_samples"] == 7 and got["chat_template_kwargs"] == {"enable_thinking": False}
    assert drv.eval_arguments(bench, {"apply_chat_template": False, "num_samples": None}) == (
        ["--apply_chat_template", "false"],
        {},
    )
    with pytest.raises(ValueError, match="takes no option 'num_fewshot'"):
        drv.eval_arguments(bench, {"num_fewshot": 3})
    with pytest.raises(ValueError, match="is a flag"):
        drv.eval_arguments(bench, {"cot": "yes"})


def test_a_spec_states_a_deployment_and_its_layout(site):
    disagg_test = _disagg_test(site)
    # A side's servers are the proxy's config's, a server's ranks its own options'.
    assert disagg.DisaggSpec.from_test(disagg_test, site).servers() == [
        ("ctx0", 2),
        ("ctx1", 2),
        ("gen0", 4),
    ]
    gang = verification.declared(
        "disagg",
        "two_node_hop",
        {
            "purpose": "2-node disagg pytest",
            "pytest": "tests/x/test_y.py::TestZ::test_hop",
            "devices": 4,
            "nodes": 2,
        },
    )
    assert gang.gang_nodes == 2 and disagg.job_span(site, gang, 1) == (2, False)
    found: list[str] = []
    verification.validate(
        {
            "verification": {
                "disagg": {
                    "e2e": {
                        "deployment": site["verification"]["disagg"]["e2e"]["deployment"],
                        "pytest": "tests/x/test_y.py::TestZ::test_hop",
                    }
                }
            }
        },
        found,
        features={"core", "disagg"},
        member_error=lambda _: None,
    )
    assert any("both 'deployment' and 'pytest'" in msg for msg in found), found

    def layout(*servers, per_node=4):
        nodes, slots = disagg.plan_layout(servers, per_node)
        return nodes, {name: (s.node, s.nodes, s.devices) for name, s in slots.items()}

    whole = (0, 1, 2, 3)
    shared = {"ctx0": (0, 1, (0, 1)), "ctx1": (0, 1, (2, 3)), "gen0": (1, 1, whole)}
    assert layout(("ctx0", 2), ("ctx1", 2), ("gen0", 4)) == (2, shared)
    assert layout(("ctx0", 16), ("gen0", 16)) == (8, {"ctx0": (0, 4, whole), "gen0": (4, 4, whole)})
    assert layout(("ctx0", 4), ("gen0", 4), per_node=None)[0] == 1
    with pytest.raises(ValueError, match="a world wider than a node takes whole nodes"):
        layout(("ctx0", 6), ("gen0", 2))


@pytest.mark.parametrize(
    ("members", "ctx", "gen", "nodes", "lead"),
    [
        (["dep16"], (16, 1), (16, 1), 8, True),  # a server a side, each across four nodes
        (["tep4"], (2, 1), (2, 1), 1, False),  # both sides on one node
    ],
)
def test_the_specs_of_the_real_cases_load_and_size_their_checks_jobs(
    task_file, tmp_path, monkeypatch, members, ctx, gen, nodes, lead
):
    spec = yaml.safe_load(task_file.read_text())
    spool = tmp_path / "spool"
    spool.mkdir()
    spec.update(parallel="unified", members=members, features=["disagg"])
    spec["environment"].update(
        kind="session_spool",
        spool=str(spool),
        gpus_per_node=4,
        step_args=["--container-image=/images/trtllm.sqsh", "--container-name=mv2flow"],
        sessions=[{"name": "gates", "spool": str(spool), "role": "gates", "nodes": max(nodes, 4)}],
    )
    _deployment(task_file.parent / "stated", ctx, gen)  # named relative to the spec
    spec["verification"] = {
        "disagg": {
            "e2e": {
                "deployment": {key: f"stated/{key}.yaml" for key in task_schema.DEPLOYMENT_FILES},
            }
        }
    }
    task_file.write_text(yaml.safe_dump(spec))
    task = task_schema.load_and_validate_task_yaml(task_file)
    runner = CheckRunner.__new__(CheckRunner)
    runner.workflow = SimpleNamespace(_gate_env=lambda: resolve_environment(task, world_size=4))
    wide = runner._member_env(members[0]).nodes
    disagg_test = _disagg_test(task)
    boot_test = verification.Test("boot", "core", "boot", verification.RUN_DATASETS)
    assert disagg.job_span(task, disagg_test, wide) == (nodes, lead)
    assert disagg.job_span(task, boot_test, wide) == ((4, True) if wide > 1 else (1, False))
    assert preflight.check_disagg_placement(task, 4) == []
    # A stated deployment reads the staged data of its own benchmark.
    from agent_flow.workflows.trtllm_modeling_v2.checks import gate_cli

    staged = {"gsm8k": "/staged/gsm8k", "mmlu": "/staged/mmlu"}
    monkeypatch.setattr(datasets, "status", lambda workspace: staged)
    monkeypatch.setattr(datasets, "wait", lambda workspace, name: staged[name])
    mmlu_test = replace(disagg_test, datasets=("mmlu",))
    given = gate_cli.with_staged_dataset(tmp_path, task, mmlu_test)
    assert given["accuracy"]["dataset_path"] == "/staged/mmlu"


def test_what_is_rendered_for_a_session_of_several_nodes_and_for_a_step(site, tmp_path, capsys):
    environment = replace(
        resolve_environment(site, world_size=16),
        python="/venv/bin/python",
        env={"TMPDIR": "/scratch/tmp", "PATH": "/opt/bin", "TRITON_CACHE_DIR": "/shared/cache"},
        step_args=("--container-image=/images/IMAGE.sqsh", "--container-name=mv2flow"),
    ).at_width(8)
    line = environment.python_command(["driver.py", "--spec", "x.json"])
    assert line.startswith(
        "srun --overlap --mpi=pmix --kill-on-bad-exit=1 --nodes=2 --ntasks=8 --ntasks-per-node=4 "
        '--nodelist="$MV2FLOW_JOB_HOSTS" --container-image=/images/IMAGE.sqsh '
        "--container-name=mv2flow bash -c "
    )
    assert (
        """'[ -r "$1/session_env.sh" ] && . "$1/session_env.sh"; cd "$2" && shift 2 && """
        """export PATH=/venv/bin:/opt/bin:"$PATH" && exec env "$@"' step "${MV2FLOW_SPOOL:-}" """
        """"$PWD" PYTHONPATH="${PYTHONPATH:-}" """
    ) in line
    # Explicit TRITON_CACHE_DIR is preserved and suffixed per node; unset falls back to TMPDIR.
    assert line.endswith(
        " TMPDIR=/scratch/tmp TRITON_CACHE_DIR=/shared/cache "
        f"CUDA_VISIBLE_DEVICES=0,1,2,3 {NODE_TRITON_CACHE} trtllm-llmapi-launch "
        "/venv/bin/python driver.py --spec x.json"
    )
    fallback_env = replace(environment, env={"TMPDIR": "/scratch/tmp", "PATH": "/opt/bin"})
    assert fallback_env.python_command(["driver.py"]).endswith(
        " TMPDIR=/scratch/tmp TRITON_CACHE_DIR=/scratch/tmp/triton-cache "
        f"CUDA_VISIBLE_DEVICES=0,1,2,3 {NODE_TRITON_CACHE} trtllm-llmapi-launch "
        "/venv/bin/python driver.py"
    )
    one = environment.python_command(["probe.py"], single_process=True)
    assert "--mpi=none --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --ntasks-per-node=1" in one
    assert one.endswith(f"CUDA_VISIBLE_DEVICES= {NODE_TRITON_CACHE} /venv/bin/python probe.py")
    narrow = replace(environment, nodes=1, world_size=4).command("x")
    assert "mpirun -n 4" in narrow and "TRITON_CACHE_DIR=/shared/cache" in narrow
    told = replace(environment, world_size=16, spool="/s").describe()
    assert "16 ranks spans 4 nodes here: only `trtllm-modeling-v2 gate ...` starts it" in told
    assert "mpirun -n 16" not in told
    # The lead keeps the allocation's identity and drops a task's; it may stop its own children.
    kept = sched.lead_environment(
        {"SLURM_JOB_ID": "7", "SLURM_JOB_NODELIST": "a,b", "SLURM_PROCID": "0", "PMIX_RANK": "0",
         "SLURM_STEP_ID": "1", "OMPI_MCA_x": "y", "HOME": "/h"}
    )  # fmt: skip
    assert kept == {"SLURM_JOB_ID": "7", "SLURM_JOB_NODELIST": "a,b", "HOME": "/h"}
    assert not sched.is_mpi_attached(kept, job_identity=True) and sched.is_mpi_attached(kept)
    assert sched.is_mpi_attached({**kept, "SLURM_PROCID": "3"}, job_identity=True)
    task = {"environment": {**site["environment"], "env": {"TMPDIR": "/scratch/t"}}}
    task["environment"]["sessions"][0].update(time_limit="4h", gpus_per_node=4)
    spec_file = tmp_path / "render.yaml"
    spec_file.write_text(yaml.safe_dump(task))
    assert sessions.main(["render", "--task", str(spec_file), "--name", "gates"]) == 0
    entry, lead, given = (Path(line) for line in capsys.readouterr().out.split())
    assert [p.name for p in (entry, lead, given)] == [
        "session_entry.sh", "session_lead.sh", "session_env.sh",
    ]  # fmt: skip
    said = lead.read_text().rstrip()
    assert said.endswith("--lead --time-limit 14400 --handover-lead 3600 --session gates")
    assert "TMPDIR" not in said and "--gpus" not in said
    assert "export TMPDIR=/scratch/t\n" in given.read_text()
    assert given.read_text().endswith("export FROM_SESSION=entry\n")
    given.unlink()  # written elsewhere, the entry leaves what a step reads in the spool
    moved = sessions.install_session_entry(task, "gates", out=tmp_path / "out" / "session_entry.sh")
    assert moved.with_name("session_lead.sh").exists() and given.exists()
    assert not moved.with_name("session_env.sh").exists()
    task["environment"]["sessions"][0]["nodes"] = 1
    other = sessions.install_session_entry(task, "gates", out=tmp_path / "one" / "session_entry.sh")
    assert not other.with_name("session_lead.sh").exists()


def test_a_job_across_nodes_is_run_once_by_the_lead_after_its_nodes_drained(site, tmp_path):
    spool = Path(site["environment"]["spool"])
    paths = sched.SpoolPaths(spool)
    watchers = [_scheduler(spool, "batch", lead=True), *(_scheduler(spool, h) for h in (A, B))]
    said = tmp_path / "said"

    def run(name, header, body):
        """Queue a job and tick every watcher in turn until one has recorded it."""
        (paths.pending / f"{name}.sh").write_text(
            f"#!/bin/bash\n#spool: {header} wall=60\n{body}\n"
        )
        for _ in range(500):
            for watcher in watchers:
                watcher.tick()
            if (paths.done / f"{name}.json").exists():
                return json.loads((paths.done / f"{name}.json").read_text())
            time.sleep(0.01)
        raise AssertionError([watcher.pending_reasons for watcher in watchers])

    body = (
        f'echo "$MV2FLOW_JOB_NODES $MV2FLOW_JOB_HOSTS ${{SLURM_JOB_ID:-}} ${{SLURM_PROCID:-none}}" '
        f">> {said}; ls {paths.gangs}/* > /dev/null"
    )
    record = run("gate-wide", "gpus=all nodes=2 lead=1", body)
    assert (record["rc"], record["watcher"], record["hosts"]) == (0, "batch-lead", [A, B])
    assert said.read_text() == f"2 {A},{B} {ALLOCATION} none\n"
    assert not any(paths.gangs.iterdir())
    # Without a lead a job of several nodes runs on each; the lead takes no node's job.
    each = run("gate-each", "gpus=all nodes=2", f'echo "part $MV2FLOW_JOB_NODE_RANK" >> {said}')
    assert each["rc"] == 0 and sorted(said.read_text().splitlines()[1:]) == ["part 0", "part 1"]
    assert run("gate-one", "gpus=1", "true")["watcher"] in (f"{A}-w", f"{B}-w")
    # A lead holds no device: the gate pool does not take it for a free node.
    job = placement.JobNeeds.from_script("x", "#spool: gpus=all nodes=2 lead=1\n")
    assert placement.assess(spool, job, stale_s=180, now=time.time()).devices == 4
    watchers[2].config.ends_at = time.time() + 10
    watchers[2].heartbeat()
    assert not placement.assess(spool, job, stale_s=180, now=time.time()).can_take
    _scheduler(tmp_path / "alone", "batch", lead=True)
    alone = placement.assess(tmp_path / "alone", job, stale_s=180, now=time.time())
    assert alone.reasons == ["no watcher has ever heart-beat there"]
    # Nor for the nodes of one allocation beside the lead of another, a node short.
    for host, allocation, lead in (
        (A, "1", False),
        (B, "1", False),
        (A, "2", False),
        ("b", "2", True),
    ):
        _scheduler(tmp_path / "narrow", host, lead=lead, allocation=allocation)
    narrow = placement.assess(tmp_path / "narrow", job, stale_s=180, now=time.time())
    assert narrow.reasons == ["the job spans 2 nodes under a lead: no allocation here has them"]


def test_a_node_outlives_a_record_its_lead_removes_under_it(site):
    spool = Path(site["environment"]["spool"])
    lead, node = _scheduler(spool, "batch", lead=True), _scheduler(spool, "nodeB")
    root = sched.SpoolPaths(spool).gangs / "gate-x"
    root.mkdir(parents=True)
    record = {"leader": lead.watcher_id, "hosts": ["batch", "nodeA", "nodeB"], "once": True}
    record["members"] = [lead.watcher_id, "nodeA-w", node.watcher_id]
    (root / sched.GANG_RECORD).write_text(json.dumps(record))
    placed = node._place

    def gone_meanwhile(spec, now):
        shutil.rmtree(root)
        return placed(spec, now)

    node._place = gone_meanwhile
    node._serve_gangs(time.time())
    assert not root.exists() and node._reserved_for == ""


def test_a_node_says_it_is_ready_only_while_this_pass_reads_its_devices_clean(site):
    spool = Path(site["environment"]["spool"])
    paths = sched.SpoolPaths(spool)
    lead, node = _scheduler(spool, "batch", lead=True), _scheduler(spool, B)
    (paths.pending / "one.sh").write_text("#!/bin/bash\n#spool: gpus=1 wall=60\ntrue\n")
    node.tick()  # reads the devices clean and starts it
    node.jobs["one"].proc.wait(timeout=30)
    root = paths.gangs / "gate-x"
    root.mkdir(parents=True)
    record = {"leader": lead.watcher_id, "hosts": ["batch", A, B], "once": True}
    record["members"] = [lead.watcher_id, f"{A}-w", node.watcher_id]
    (root / sched.GANG_RECORD).write_text(json.dumps(record))
    ready = root / sched.GANG_READY / node.watcher_id
    left = {device: 9999 for device in node.config.devices}
    for reading, said in ((left, False), ({}, True), (left, False)):
        node.device_memory_mib = lambda reading=reading: {d: reading.get(d, 0) for d in "0123"}
        node.tick()
        assert ready.exists() is said, reading


# A job of some devices ranks before a job of whole nodes only by its priority.
@pytest.mark.parametrize("ask", ["gpus=all", "gpus=2 priority=1"])
def test_a_job_across_nodes_waits_its_turn_and_a_dead_leaders_record_holds_nothing(site, ask):
    spool = Path(site["environment"]["spool"])
    paths = sched.SpoolPaths(spool)
    lead = _scheduler(spool, "batch", lead=True)
    nodes = [_scheduler(spool, host) for host in (A, B)]
    # A record a session that is gone left behind, claimed and never ended.
    stale = paths.gangs / "gate-old"
    stale.mkdir(parents=True)
    (stale / sched.GANG_RECORD).write_text(json.dumps({"leader": "gone-lead", "members": []}))
    (stale / sched.GANG_GO).write_text("{}")
    for at, (name, header) in enumerate(
        (("gate-one", ask), ("gate-wide", "gpus=all nodes=2 lead=1"))
    ):
        job = paths.pending / f"{name}.sh"
        job.write_text(f"#!/bin/bash\n#spool: {header} wall=60\nsleep 0.2\n")
        os.utime(job, (1000 + at, 1000 + at))
    lead.tick()
    # The nodes' own job was queued first: forming now would empty both nodes ahead of it.
    assert lead.pending_reasons == {"gate-wide": "queued behind gate-one"}
    assert [p.name for p in paths.gangs.iterdir()] == ["gate-old"]
    nodes[0].tick()
    assert not (paths.pending / "gate-one.sh").exists()
    lead.tick()
    assert sorted(p.name for p in paths.gangs.iterdir()) == ["gate-wide"]
    formed = json.loads((paths.gangs / "gate-wide" / sched.GANG_RECORD).read_text())
    assert formed["leader"] == lead.watcher_id and formed["hosts"] == ["batch", A, B]


def test_a_job_the_lead_cannot_start_leaves_no_record_to_hold_its_nodes(site, monkeypatch):
    spool = Path(site["environment"]["spool"])
    paths = sched.SpoolPaths(spool)
    lead = _scheduler(spool, "batch", lead=True)
    nodes = [_scheduler(spool, host) for host in (A, B)]
    (paths.pending / "gate-wide.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 lead=1 wall=60\ntrue\n"
    )
    lead.tick()
    for node in nodes:
        node.tick()

    def no_process(*args, **kwargs):
        raise OSError("Resource temporarily unavailable")

    with monkeypatch.context() as patched:
        patched.setattr(sched.subprocess, "Popen", no_process)
        lead.tick()
    assert json.loads((paths.done / "gate-wide.json").read_text())["reason"] == "launch_failed"
    assert not any(paths.gangs.iterdir())
    (paths.pending / "gate-one.sh").write_text("#!/bin/bash\n#spool: gpus=all wall=60\ntrue\n")
    nodes[0].tick()
    assert not (paths.pending / "gate-one.sh").exists() and not nodes[0].pending_reasons


def test_two_jobs_across_nodes_formed_in_one_moment_give_way(site, monkeypatch):
    spool = Path(site["environment"]["spool"])
    paths = sched.SpoolPaths(spool)
    lead = _scheduler(spool, "batch", lead=True)
    for host in (A, B):
        _scheduler(spool, host)
    (paths.pending / "gate-wide.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 lead=1 wall=60\ntrue\n"
    )
    written = sched.write_json_atomic

    def beside_another(path, data):
        if path.name == sched.GANG_RECORD:  # a node forms a job of its own meanwhile
            (paths.gangs / "gate-test").mkdir()
        written(path, data)

    monkeypatch.setattr(sched, "write_json_atomic", beside_another)
    lead.tick()
    assert [p.name for p in paths.gangs.iterdir()] == ["gate-test"]
    assert lead.pending_reasons == {"gate-wide": "gate-test was formed in the same moment"}


def test_a_member_across_two_nodes_is_one_world_and_serve_is_judged_as_on_one(site, tmp_path):
    task = {**site, "features": [], "members": ["tep8"]}
    served = serve.run_serve_gate(
        resolve_environment(site, world_size=4).at_width(8), task_data=task, runner=_answers("", 1),
        features=[], unit="core", member="tep8", workdir=tmp_path / "gates",
    )  # fmt: skip
    # The engine is one step of eight ranks over both nodes; its driver another, of one.
    server, driver = _lines(tmp_path / "gates" / "serve.core.tep8.steps")
    across = '--nodes=2 --ntasks=8 --ntasks-per-node=4 --nodelist="${HOSTS[0]},${HOSTS[1]}"'
    assert "--mpi=pmix " in server and across in server
    assert " trtllm-llmapi-launch trtllm-serve " in server
    assert "TRTLLM_DISAGG_ROLE" not in server and " CUDA_VISIBLE_DEVICES=0,1,2,3 " in server
    assert ONE in driver
    # The driver is told where the script's server reports, and its word is judged as on one node.
    asked = json.loads((tmp_path / "gates" / "serve.core.tep8.json").read_text())
    assert asked["attach"]["address"].endswith("serve.core.tep8.steps/address.server")
    assert not served.passed and "the serve driver exited 1" in served.detail
    # Import records one file a node, read as the job's.
    for node in (A, B):
        log = tmp_path / f"job.resolve.jsonl.{node}"
        log.write_text(json.dumps({"module": "tensorrt_llm", "rank": node}) + "\n")
    assert [r["rank"] for r in provenance.read_records(tmp_path / "job.resolve.jsonl")] == [A, B]


def test_a_deployment_on_one_node_is_served_and_scored_with_no_lead_and_no_step(site, tmp_path):
    stated = _deployment(tmp_path / "one", (1, 1), (2, 1))
    task = {
        **site,
        "verification": {"disagg": {"e2e": {"deployment": stated, "timeout": 120}}},
    }
    test = _disagg_test(task)
    assert disagg.DisaggSpec.from_test(test, task).device_count() == 3
    environment = replace(resolve_environment(task, world_size=4), kind="local")

    def gate(said, code=0, task=task, test=test):
        return disagg.run_disagg_gate(
            environment, task_data=task, workdir=tmp_path / "gates",
            runner=_answers(said, code), unit="disagg", member="tep4", test=test,
        )  # fmt: skip

    result = gate(_measurement(41.70))
    assert result.passed, result.detail
    assert result.detail.startswith("2 server(s) on 1 node(s) and their proxy came up; ")
    assert (result.measured, result.reference, result.samples) == (41.70, 41.77, 1319)
    # Each server on devices of the job's own with its role, an engine's launch above one rank.
    directory = tmp_path / "gates" / "e2e.disagg.tep4"
    ctx, gen, client = _lines(directory)
    assert "srun --" not in ctx + gen + client
    assert ctx.startswith("{ CUDA_VISIBLE_DEVICES=${DEVICES[0]} ") and " mpirun " not in ctx
    assert " TRTLLM_DISAGG_ROLE=context " in ctx and ctx.count(" --server_role context ") == 1
    assert gen.startswith("{ CUDA_VISIBLE_DEVICES=${DEVICES[1]},${DEVICES[2]} ")
    assert " TRTLLM_DISAGG_ROLE=generation " in gen and " --server_role generation " in gen
    assert (
        " mpirun -n 2 --oversubscribe --allow-run-as-root trtllm-llmapi-launch trtllm-serve " in gen
    )
    # Its side's file with the gate's mode.
    config = yaml.safe_load((directory / "options.gen.yaml").read_text())
    assert config == dict(tensor_parallel_size=2, moe_expert_parallel_size=2, modeling_v2="require")
    assert "--servers ctx0,gen0 --timeout 120 --protocol " in client
    assert _client_protocol(client) == ({"num_samples": 1319}, "gsm8k")
    # The evaluator returns its unrounded score alongside human-readable logs.
    turns = {
        **task["accuracy"],
        "evaluator_kwargs": {
            "apply_chat_template": True,
            "fewshot_as_multiturn": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }
    rows = "lm-eval gsm8k flexible-extract accuracy: 41.60\nlm-eval gsm8k average accuracy: 41.70\n"
    row = gate(rows + _measurement(41.70152), task={**task, "accuracy": turns})
    assert row.passed and row.measured == 41.70152, row.detail
    client = _lines(directory)[-1]
    assert _client_protocol(client) == ({**turns["evaluator_kwargs"], "num_samples": 1319}, "gsm8k")
    # What the client says of servers that did not come up, or of a benchmark that failed, is the verdict.
    why = "ctx0 ended with 3 before every server was healthy; its log says: Failed to create NIXL backend"
    down = gate(
        disagg.disagg_driver.SESSION_MARKER + " " + json.dumps({"started": False, "error": why}), 1
    )
    assert not down.passed and down.detail == f"the deployment did not start: {why}"
    failed = gate(UP, 1)
    assert not failed.passed and failed.detail.endswith("; gsm8k through it: the client exited 1")
    held = dict(max_tokens=256, n=1, best_of=None, temperature=None, top_p=None, stop=None, seed=7)
    sent = disagg.disagg_driver.request_body("m", "p", SimpleNamespace(**held))
    assert sent == {**held, "model": "m", "prompt": "p", "stream": False, "temperature": 0}
    # Greedy to the API only where the engine is: with nothing of its sampling set.
    for knob, value, sends in (("top_k", 40, None), ("temperature", 0.6, 0.6)):
        asked = disagg.disagg_driver.request_body(
            "m", "p", SimpleNamespace(**{**held, knob: value})
        )
        assert (asked[knob], asked["temperature"]) == (value, sends)


def test_a_deployment_across_nodes_is_one_step_a_server_run_once_by_the_lead(site, tmp_path):
    test = _disagg_test(site)
    assert disagg.DisaggSpec.from_test(test, site).device_count() is None
    result = disagg.run_disagg_gate(
        replace(resolve_environment(site, world_size=4), nodes=1),
        task_data=site,
        workdir=tmp_path / "gates",
        runner=_answers(_measurement(41.70)),
        unit="disagg",
        member="tep4",
        test=test,
    )
    assert result.passed, result.detail
    assert result.detail.startswith("3 server(s) on 2 node(s) and their proxy came up; ")
    directory = tmp_path / "gates" / "e2e.disagg.tep4"
    assert "run once by the session's lead" in (directory / "servers.sh").read_text()
    *servers, client = _lines(directory)
    # A step a server: its ranks, its node, its devices there, and its role in every rank.
    asked = [
        tuple(re.search(pattern, line)[1] for pattern in (
            r"--ntasks=(\d+) ", r'--nodelist="\$\{HOSTS\[(\d)\]\}" ', r" CUDA_VISIBLE_DEVICES=(\S+) ",
            r" TRTLLM_DISAGG_ROLE=(\w+) ", r" --server_role (\w+) ",
        ))
        for line in servers
    ]  # fmt: skip
    assert asked == [
        ("2", "0", "0,1", "context", "context"),
        ("2", "0", "2,3", "context", "context"),
        ("4", "1", "0,1,2,3", "generation", "generation"),
    ]
    for line in servers:
        assert "--mpi=pmix " in line and " UCX_TLS='^cuda_ipc' " in line
        assert " trtllm-llmapi-launch trtllm-serve " in line
    assert ONE in client
    assert "TRTLLM_DISAGG_ROLE" not in client and "--servers ctx0,ctx1,gen0 " in client
    # The proxy gets the deployment's own config with the servers' addresses.
    stated = {"max_retries": 2, "context_servers": {"num_instances": 2}}
    proxy = disagg.disagg_driver.proxy_config(stated, "/m", ["a:1", "a:2"], ["b:3"])
    assert (proxy["max_retries"], proxy["port"], proxy["model"]) == (2, 0, "/m")
    assert proxy["context_servers"] == {"num_instances": 2, "urls": ["a:1", "a:2"]}
    assert proxy["generation_servers"] == {"urls": ["b:3"]}


def test_preflight_refuses_what_no_gates_session_holds(site):
    held = site["environment"]["sessions"][0]
    wide = {**site, "features": [], "members": ["tep4", "dep16"], "verification": {}}
    wide["environment"] = {**site["environment"], "sessions": []}
    with pytest.raises(preflight.PreflightError, match="needs 4 nodes in one session_spool"):
        preflight.check_disagg_placement(wide, 16)
    wide["environment"]["sessions"] = [{**held, "nodes": 4}]
    assert preflight.check_disagg_placement(wide, 16) == []
    with pytest.raises(preflight.PreflightError, match="`tep6` is one world of 6 ranks"):
        preflight.check_disagg_placement({**wide, "members": ["tep6"]}, 6)
    variant = {
        **site,
        "features": [],
        "verification": {},
        "variants": {"wide": {"members": ["tep16"]}},
    }
    with pytest.raises(preflight.PreflightError, match="needs 4 nodes in one session_spool"):
        preflight.check_disagg_placement(variant, 4)
    short = {**site, "environment": {**site["environment"], "sessions": []}}
    with pytest.raises(preflight.PreflightError, match="needs 2 nodes in one session_spool"):
        preflight.check_disagg_placement(short, 4)
    narrow = {**held, "name": "narrow", "spool": "/narrow", "gpus_per_node": 2, "time_limit": "8h"}
    site["environment"]["sessions"] = [{**held, "nodes": 1, "time_limit": "8h"}, narrow]
    with pytest.raises(preflight.PreflightError, match="disagg.*no gates session fits"):
        preflight.check_gate_budgets(site)
    site["environment"]["sessions"] = [held]
    # Explicit wide members and oversized module tests in verification are checked too.
    wide_custom = {
        **site,
        "features": [],
        "verification": {
            "core": {
                "wide_ctx": {
                    "purpose": "wide check",
                    "pytest": "tests/x/test_w.py::test_a",
                    "members": ["tep16"],
                }
            }
        },
    }
    with pytest.raises(preflight.PreflightError, match="needs 4 nodes in one session_spool"):
        preflight.check_disagg_placement(wide_custom, 4)
    oversized_module = {
        **site,
        "features": [],
        "verification": {
            "core": {
                "too_wide": {
                    "purpose": "module test wider than a node",
                    "pytest": "tests/x/test_m.py::test_a",
                    "devices": 8,
                }
            }
        },
    }
    with pytest.raises(preflight.PreflightError, match="more than the 4 devices one node holds"):
        preflight.check_disagg_placement(oversized_module, 4)
    # Custom multi-node per-node gang disagg pytest under verification.disagg without e2e.
    custom_gang = {
        **site,
        "features": ["disagg"],
        "environment": {**site["environment"], "sessions": [{**held, "nodes": 2}]},
        "verification": {
            "disagg": {
                "two_node_hop": {
                    "purpose": "verify KV hand-off across 2 nodes",
                    "pytest": "tests/x/test_d.py::test_hop",
                    "devices": 4,
                    "nodes": 2,
                    "stage": "delivery",
                }
            }
        },
    }
    assert any("2 node(s)" in n for n in preflight.check_disagg_placement(custom_gang, 4))
    tests = contract_mod.run_tests(custom_gang, 4)
    assert [
        (t.feature, t.name, t.runner, t.gang_nodes) for t in tests if t.feature == "disagg"
    ] == [("disagg", "two_node_hop", verification.RUN_PYTEST, 2)]


def test_e2e_and_whole_model_pytest_launch_the_engine_world_by_topology(site, tmp_path):
    tree = Path(site["trtllm_repo_path"])
    (tree / "tests" / "integration" / "defs").mkdir(parents=True, exist_ok=True)
    (tree / "tests" / "integration" / "defs" / "pytest.ini").write_text("[pytest]\n")
    task = {**site, "features": [], "members": ["tp1", "tep4", "tep8"]}
    base_env = replace(resolve_environment(task, world_size=4), python="/venv/bin/python")
    e2e_test = verification.Test(
        name="e2e",
        feature="core",
        purpose="e2e",
        runner=verification.RUN_DATASETS,
        datasets=("generate", "gsm8k"),
    )
    whole_test = verification.Test(
        name="long_ctx",
        feature="core",
        purpose="whole-model pytest",
        runner=verification.RUN_PYTEST,
        nodes=("tests/integration/defs/test_w.py::test_long[{member}]",),
        members=("tep4", "tep8"),
    )
    module_test = verification.Test(
        name="routing",
        feature="core",
        purpose="module pytest",
        runner=verification.RUN_PYTEST,
        nodes=("tests/unittest/test_r.py::test_route",),
        devices=2,
    )

    def capture(call):
        seen: list[str] = []

        def runner(command, env=None, timeout=0):
            seen.append(command)
            return CommandResult(returncode=1)

        call(runner)
        return seen[0]

    # tp1: single scrubbed process with TLLM_WORKER_USE_SINGLE_PROCESS=1, no launcher.
    tp1_cmd = capture(
        lambda r: e2e.run_e2e(
            base_env.at_width(1),
            task_data=task,
            test=e2e_test,
            member="tp1",
            node=e2e.node_id("fam", "tgt", "core", "e2e", "tp1"),
            workdir=tmp_path / "g1",
            runner=r,
        )
    )
    assert "TLLM_WORKER_USE_SINGLE_PROCESS=1" in tp1_cmd
    assert (
        "mpirun " not in tp1_cmd
        and "srun " not in tp1_cmd
        and "trtllm-llmapi-launch" not in tp1_cmd
    )
    assert f"{e2e.RESULTS_ENV}=" in tp1_cmd

    # Single-node multi-GPU (tep4): mpirun + trtllm-llmapi-launch for both e2e and whole-model pytest.
    for cmd in (
        capture(
            lambda r: e2e.run_e2e(
                base_env.at_width(4),
                task_data=task,
                test=e2e_test,
                member="tep4",
                node=e2e.node_id("fam", "tgt", "core", "e2e", "tep4"),
                workdir=tmp_path / "g4",
                runner=r,
            )
        ),
        capture(
            lambda r: user_tests.run_user_test(
                base_env.at_width(4),
                task_data=task,
                test=whole_test,
                workdir=tmp_path / "u4",
                runner=r,
                member="tep4",
                features=[],
            )
        ),
    ):
        assert "mpirun -n 4 --oversubscribe --allow-run-as-root trtllm-llmapi-launch " in cmd
        assert "TLLM_WORKER_USE_SINGLE_PROCESS" not in cmd and "srun " not in cmd

    # Cross-node (tep8 on 2x4-GPU nodes): srun --mpi=pmix + trtllm-llmapi-launch across all hosts.
    across = (
        "srun --overlap --mpi=pmix --kill-on-bad-exit=1 --nodes=2 --ntasks=8 "
        '--ntasks-per-node=4 --nodelist="$MV2FLOW_JOB_HOSTS"'
    )
    for cmd in (
        capture(
            lambda r: e2e.run_e2e(
                base_env.at_width(8),
                task_data=task,
                test=e2e_test,
                member="tep8",
                node=e2e.node_id("fam", "tgt", "core", "e2e", "tep8"),
                workdir=tmp_path / "g8",
                runner=r,
            )
        ),
        capture(
            lambda r: user_tests.run_user_test(
                base_env.at_width(8),
                task_data=task,
                test=whole_test,
                workdir=tmp_path / "u8",
                runner=r,
                member="tep8",
                features=[],
            )
        ),
    ):
        assert across in cmd
        assert (
            f" CUDA_VISIBLE_DEVICES=0,1,2,3 {NODE_TRITON_CACHE} trtllm-llmapi-launch "
            "/venv/bin/python -m pytest " in cmd
        )
        assert "--mpi=none" not in cmd and "TLLM_WORKER_USE_SINGLE_PROCESS" not in cmd
        assert "MV2FLOW_JOB_NODE_RANK" not in cmd

    # Module pytest stays single-process (no mpirun / launcher).
    mod_cmd = capture(
        lambda r: user_tests.run_user_test(
            base_env.at_width(2),
            task_data=task,
            test=module_test,
            workdir=tmp_path / "m2",
            runner=r,
            member="tp2",
        )
    )
    assert "mpirun " not in mod_cmd and "trtllm-llmapi-launch" not in mod_cmd

    # Per-node gang pytest via user_tests (verification with nodes=2) stays one scrubbed pytest per node.
    gang_test = verification.Test(
        name="two_node_hop",
        feature="disagg",
        purpose="2-node disagg hop",
        runner=verification.RUN_PYTEST,
        nodes=("tests/integration/defs/test_d.py::test_hop",),
        devices=4,
        gang_nodes=2,
    )
    gang_cmd = capture(
        lambda r: user_tests.run_user_test(
            base_env.at_width(8),
            task_data=task,
            test=gang_test,
            workdir=tmp_path / "dg",
            runner=r,
            member="tp4",
        )
    )
    assert 'test "${MV2FLOW_JOB_NODES:?missing gang node count}" -eq 2' in gang_cmd
    assert "trtllm-llmapi-launch" not in gang_cmd and "srun " not in gang_cmd

    # launch_world and per-node gang (nodes > 1) are mutually exclusive.
    with pytest.raises(ValueError, match="launch_world"):
        pytest_node.node_command(
            base_env.at_width(8),
            tree,
            "tests/integration/defs/test_w.py::test_a",
            tmp_path / "r.xml",
            nodes=2,
            launch_world=True,
        )


def test_flow_env_vars_survive_llmapi_launch_mpi_blacklist():
    launcher = Path(__file__).resolve().parents[4] / "tensorrt_llm/llmapi/trtllm-llmapi-launch"
    text = launcher.read_text(encoding="utf-8")
    match = re.search(r"mpi_blacklist=\(([^)]+)\)", text)
    assert match is not None, f"mpi_blacklist not found in {launcher}"
    prefixes = tuple(match.group(1).split())
    assert "MV2_" in prefixes
    forwarded = (
        e2e.RESULTS_ENV,
        e2e.REFERENCES_ENV,
        e2e.DATASETS_ENV,
        e2e.MODELS_ROOT_ENV,
        *verification.HANDOVER_ENV,
        pytest_node.ARTIFACTS_ENV,
        check_runtime.MODELING_V2_ENV,
        check_runtime.STEP_CONTRACT_ENV,
        "HF_DATASETS_OFFLINE",
        "HF_HUB_OFFLINE",
    )
    stripped = [
        (name, prefix) for name in forwarded for prefix in prefixes if name.startswith(prefix)
    ]
    assert stripped == [], f"trtllm-llmapi-launch would strip {stripped}"


def test_relative_workdir_still_produces_absolute_report_and_results_paths(
    site, tmp_path, monkeypatch
):
    tree = Path(site["trtllm_repo_path"])
    (tree / "tests" / "integration" / "defs").mkdir(parents=True, exist_ok=True)
    (tree / "tests" / "integration" / "defs" / "pytest.ini").write_text("[pytest]\n")
    monkeypatch.chdir(tmp_path)
    task = {**site, "features": [], "members": ["tp1"]}
    env = resolve_environment(task, world_size=1)
    test = verification.Test(
        name="e2e",
        feature="core",
        purpose="e2e",
        runner=verification.RUN_DATASETS,
        datasets=("generate",),
    )
    seen: list[str] = []

    def runner(command, env=None, timeout=0):
        seen.append(command)
        junit = re.search(r"--junitxml=('[^']*'|\S+)", command)
        results = re.search(rf"{e2e.RESULTS_ENV}=('[^']*'|\S+)", command)
        assert junit and results
        junit_path = Path(junit.group(1).strip("'"))
        results_path = Path(results.group(1).strip("'"))
        assert junit_path.is_absolute() and results_path.is_absolute()
        junit_path.write_text('<testsuite><testcase name="t"/></testsuite>', encoding="utf-8")
        results_path.write_text(
            json.dumps({"dataset": "generate", "kind": "generate", "passed": True}) + "\n",
            encoding="utf-8",
        )
        return CommandResult(returncode=0)

    result, lines = e2e.run_e2e(
        env,
        task_data=task,
        test=test,
        member="tp1",
        node=e2e.node_id("fam", "tgt", "core", "e2e", "tp1"),
        workdir=Path("relative-gates/core"),
        runner=runner,
    )
    assert result.passed and len(lines) == 1 and seen


@pytest.mark.parametrize("generation_mtp, expected", [(True, 88.50), (False, 41.77)])
@pytest.mark.parametrize("unit", ["disagg", None])
def test_stated_disagg_uses_same_reference_discriminators_as_preflight(
    site, tmp_path, generation_mtp, expected, unit
):
    ref_path = tmp_path / "reference.yaml"
    ref_path.write_text(
        yaml.safe_dump(
            {"org/model": [{"accuracy": 41.77}, {"spec_dec_algo": "MTP", "accuracy": 88.50}]}
        ),
        encoding="utf-8",
    )
    task = {**site, "features": ["disagg"] if generation_mtp else ["mtp", "disagg"]}
    if generation_mtp:
        path = Path(task["verification"]["disagg"]["e2e"]["deployment"]["generation"])
        options = yaml.safe_load(path.read_text())
        options["speculative_config"] = {"decoding_type": "MTP"}
        path.write_text(yaml.safe_dump(options))
    test = _disagg_test(task)
    notes = preflight.check_accuracy_anchors(task, ["core", "mtp", "disagg"])
    assert any("accuracy anchor [disagg]:" in n and f"= {expected:g} " in n for n in notes), notes
    result = disagg.run_disagg_gate(
        replace(resolve_environment(task, world_size=4), nodes=1),
        task_data=task,
        workdir=tmp_path / "gates",
        runner=_answers(_measurement(expected)),
        unit=unit,
        member="tep4",
        test=test,
    )
    assert result.passed, result.detail
    assert result.reference == expected


def test_verification_unifies_custom_disagg_deployments_gang_pytests_and_serve(site, tmp_path):
    alt = _deployment(tmp_path / "alt", (1, 1), (1, 1))
    ref_dir = Path(site["trtllm_repo_path"]) / "tests/integration/defs/accuracy/references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "mmlu.yaml").write_text(yaml.safe_dump({"org/model": [{"accuracy": 72.0}]}))
    task = {
        **site,
        "accuracy": {"evaluator_kwargs": {"apply_chat_template": True}},
        "verification": {
            "core": {
                "serve": {
                    "enabled": True,
                    "prompt": "Hello world",
                    "max_tokens": 16,
                    "timeout": 900,
                }
            },
            "disagg": {
                "e2e": {
                    "deployment": site["verification"]["disagg"]["e2e"]["deployment"],
                    "env": {"UCX_TLS": "^cuda_ipc"},
                    "timeout": 120,
                },
                "alt_mmlu": {
                    "purpose": "custom deployment scoring mmlu",
                    "deployment": alt,
                    "datasets": ["mmlu"],
                    "evaluator_kwargs": {"num_samples": 16},
                    "timeout": 600,
                    "stage": "delivery",
                },
                "two_node_hop": {
                    "purpose": "custom 2-node gang disagg pytest",
                    "pytest": "tests/integration/defs/accuracy/test_d.py::test_hop",
                    "devices": 4,
                    "nodes": 2,
                    "stage": "delivery",
                },
            },
        },
    }
    tests = {(t.feature, t.name): t for t in contract_mod.run_tests(task, 4)}
    serve_test = tests[("core", "serve")]
    serve_spec = serve.ServeSpec.from_test(serve_test)
    assert (serve_spec.prompt, serve_spec.max_tokens, serve_spec.timeout) == (
        "Hello world",
        16,
        900,
    )
    alt_test = tests[("disagg", "alt_mmlu")]
    assert (alt_test.runner, alt_test.datasets, alt_test.stage) == (
        verification.RUN_DISAGG,
        ("mmlu",),
        verification.STAGE_DELIVERY,
    )
    # Optional accuracy.reference_yaml defaults to references/<dataset>.yaml and merges per-test evaluator_kwargs.
    res = disagg.run_disagg_gate(
        replace(resolve_environment(task, world_size=4), kind="local"),
        task_data=task,
        workdir=tmp_path / "gates",
        runner=_answers(_measurement(73.0, 57)),
        unit="disagg",
        member="tep4",
        test=alt_test,
    )
    assert res.passed and res.reference == 72.0 and res.name == "alt_mmlu", res.detail
    assert res.samples == 57
    assert res.floor == pytest.approx(
        eval_score.hypothesis_threshold(
            site["trtllm_repo_path"], "MMLU", 72.0, row={"num_samples": 57}
        ).value
    )
    client = _lines(tmp_path / "gates" / "alt_mmlu.disagg.tep4")[-1]
    assert _client_protocol(client) == ({"apply_chat_template": True, "num_samples": 16}, "mmlu")
    # Custom gang pytest has nodes=2 and lead=False.
    gang_test = tests[("disagg", "two_node_hop")]
    assert disagg.job_span(task, gang_test, 1) == (2, False)
    assert preflight.check_disagg_placement(task, 4) == [
        "disagg.two_node_hop: runs on 4 device(s) per node across 2 node(s)"
    ]


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"accuracy": 75.0, "num_samples": 0}, "invalid threshold settings"),
        ({"accuracy": 75.0, "num_samples": 16, "sigma": 1e200}, "invalid threshold settings"),
        ({"accuracy": 75.0}, "missing hypothesis test constants"),
    ],
)
def test_invalid_and_missing_threshold_settings_are_distinguished(
    site, tmp_path: Path, row: dict, expected: str
) -> None:
    repo = Path(site["trtllm_repo_path"])
    (repo / eval_score.ACCURACY_CORE).write_text("class GSM8K:\n    ALPHA = 0.05\n    SIGMA = 50\n")
    (tmp_path / "reference.yaml").write_text(yaml.safe_dump({"org/model": [row]}))
    result = disagg.run_disagg_gate(
        resolve_environment(site, world_size=4),
        task_data=site,
        test=_disagg_test(site),
        workdir=tmp_path / "gates",
        runner=lambda *_: pytest.fail("invalid threshold launched an engine"),
        unit="disagg",
        member="tep4",
    )
    assert not result.passed and expected in result.detail


def test_explicit_threshold_forwards_row_sample_limit_without_a_task_constant(
    site, tmp_path: Path
) -> None:
    repo = Path(site["trtllm_repo_path"])
    (repo / eval_score.ACCURACY_CORE).write_text("class GSM8K:\n    ALPHA = 0.05\n    SIGMA = 50\n")
    row = {"accuracy": 73.0, "num_samples": 16, "threshold": 71.9295}
    (tmp_path / "reference.yaml").write_text(yaml.safe_dump({"org/model": [row]}))
    result = disagg.run_disagg_gate(
        resolve_environment(site, world_size=4),
        task_data=site,
        test=_disagg_test(site),
        workdir=tmp_path / "gates",
        runner=_answers("lm-eval gsm8k average accuracy: 71.93\n" + _measurement(71.92949, 15)),
        unit="disagg",
        member="tep4",
    )
    assert not result.passed and result.measured == 71.92949 and result.samples == 15
    assert result.floor == row["threshold"]
    assert (
        _client_protocol(_lines(tmp_path / "gates" / "e2e.disagg.tep4")[-1])[0]["num_samples"] == 16
    )
    del row["threshold"]
    assert eval_score.hypothesis_threshold(repo, "GSM8K", 73.0, row=row).samples == 16


def test_longbench_text_passes_use_endpoint_token_ids_in_order():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    received = []

    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, request))
            ids = [request["prompt"][0]]
            body = json.dumps({"choices": [{"index": 0, "token_ids": ids, "text": ""}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    tokenizer = SimpleNamespace(
        encode=lambda text: list(text.encode()), decode=lambda ids, **kwargs: bytes(ids).decode()
    )
    with HTTPServer(("127.0.0.1", 0), Proxy) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        llm = disagg.disagg_driver.EndpointLLM(
            f"http://127.0.0.1:{server.server_port}", "model", tokenizer, token_ids=True
        )
        try:
            first = llm.generate_async("reason").result(timeout=10)
            answers = llm.generate(["answer", "next"])
        finally:
            llm.shutdown()
            server.shutdown()
            thread.join()
    assert first.prompt_token_ids == list(b"reason")
    assert [(out.outputs[0].text, out.outputs[0].token_ids) for out in [first, *answers]] == [
        ("r", [ord("r")]),
        ("a", [ord("a")]),
        ("n", [ord("n")]),
    ]
    assert len(received) == 3
    assert all(path == "/v1/completions" and req["detokenize"] is False for path, req in received)


def test_mmmu_deployment_requires_a_multimodal_pytest(task_file, tmp_path: Path) -> None:
    task = yaml.safe_load(task_file.read_text())
    task["features"] = ["disagg"]
    entry = {"deployment": _deployment(tmp_path / "mmmu", (1, 1), (1, 1)), "datasets": ["gsm8k"]}
    task["verification"] = {"disagg": {"e2e": entry}}
    task_schema.validate_task(task, task_file)
    supported = _disagg_test(task)

    entry["datasets"] = ["mmmu"]
    with pytest.raises(task_schema.TaskSchemaError, match="mmmu.*pytest:"):
        task_schema.validate_task(task, task_file)
    with pytest.raises(task_schema.TaskSchemaError, match="mmmu.*pytest:"):
        contract_mod.compile_contract(task, world_size=4)
    verdict = disagg.run_disagg_gate(
        resolve_environment(task, world_size=4),
        task_data=task,
        workdir=tmp_path / "gates",
        runner=lambda *_: pytest.fail("an unsupported deployment started a job"),
        unit="disagg",
        member="tp1",
        test=replace(supported, datasets=("mmmu",)),
    )
    assert not verdict.passed and "pytest:" in verdict.detail

    task["verification"]["disagg"]["e2e"] = {"pytest": "tests/test_mmmu.py::test_deployment"}
    task_schema.validate_task(task, task_file)
    assert _disagg_test(task).runner == verification.RUN_PYTEST


def test_each_node_of_a_step_compiles_into_its_own_triton_cache(tmp_path):
    """Two nodes sharing one TMPDIR on network storage get a Triton cache each.

    The wrapper the step puts before its command narrows ``TRITON_CACHE_DIR`` to the node
    (``SLURMD_NODENAME``, else the host name), keeps a leading assignment in the command
    working, and runs the command itself.
    """
    import shlex
    import subprocess

    shared = tmp_path / "triton-cache"
    seen = {}
    for node in ("node-a", "node-b"):
        script = (
            f"env TRITON_CACHE_DIR={shlex.quote(str(shared))} {NODE_TRITON_CACHE} "
            "MARK=ran sh -c 'echo \"$TRITON_CACHE_DIR $MARK\"'"
        )
        done = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "SLURMD_NODENAME": node},
            check=True,
        )
        seen[node] = done.stdout.split()
        # A narrow member on a watcher must not set the cache back to the common root.
        env = resolve_environment(
            {"environment": {"kind": "session_spool", "env": {"TRITON_CACHE_DIR": str(shared)}}}
        )
        assert f"export {env.prefix.split()[-1]}" in env.describe()
        command = env.command(["sh", "-c", 'printf "%s" "$TRITON_CACHE_DIR"'])
        actual = subprocess.check_output(
            ["bash", "-c", command],
            text=True,
            env={"PATH": "/usr/bin:/bin", "HOSTNAME": node, "TRITON_CACHE_DIR": str(shared / node)},
        )
        assert actual == str(shared / node)
    assert seen == {
        "node-a": [str(shared / "node-a"), "ran"],
        "node-b": [str(shared / "node-b"), "ran"],
    }
