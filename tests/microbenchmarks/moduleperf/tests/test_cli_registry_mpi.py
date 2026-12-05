# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for registry importability, CLI dry-run planning, and MPI helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import moduleperf.cli as cli
import pytest
from moduleperf.adapters.registry import adapter_name_for_impl, adapter_names, get_adapter_class
from moduleperf.cli import build_plan, dry_run_payload, load_cases
from moduleperf.runner.mpi import (
    MpiLayout,
    build_mpirun_command,
    build_torchrun_command,
    detect_rank_info,
    initialize_device_from_local_rank,
)
from moduleperf.specs import MOE_CSV_COLUMNS

pytestmark = pytest.mark.cpu_only


def test_registry_imports_all_adapter_stubs_cleanly():
    assert adapter_names() == (
        "attention_op",
        "attention_subgraph",
        "attention_v1",
        "moe_op",
        "moe_subgraph",
        "moe_v1",
    )
    for name in adapter_names():
        cls = get_adapter_class(name)
        assert cls.__name__.lower().startswith(("moe", "attention"))
    assert adapter_name_for_impl("moe", "v2_op") == "moe_op"
    assert adapter_name_for_impl("attention", "v2_op") == "attention_op"
    assert adapter_name_for_impl("attention", "v1_mla") == "attention_v1"


def test_smoke_cases_validate_and_expand_without_gpu():
    cases_dir = Path(__file__).resolve().parents[1] / "cases"
    loaded = load_cases([cases_dir / "smoke_moe.csv", cases_dir / "smoke_attention.csv"])
    assert len(loaded) == 16
    plan = build_plan(loaded)
    assert len(plan) == 16
    payload = dry_run_payload(plan)
    assert payload["candidate_count"] == 16
    assert {entry["status"] for entry in payload["candidates"]} == {"planned"}
    assert all(entry["candidate_id"].endswith("__time") for entry in payload["candidates"])
    assert {entry["adapter"] for entry in payload["candidates"]} == {
        "moe_op",
        "moe_subgraph",
        "moe_v1",
        "attention_op",
        "attention_v1",
    }


def test_mpi_layout_is_single_node_and_size_limited():
    assert MpiLayout(world_size=4).validate().world_size == 4
    with pytest.raises(ValueError, match=r"\[1, 4\]"):
        MpiLayout(world_size=5).validate()
    with pytest.raises(NotImplementedError, match="single-node"):
        MpiLayout(world_size=4, nodes=2).validate()


def test_mpirun_and_torchrun_command_builders():
    mpirun = build_mpirun_command(2, ["python3", "-m", "moduleperf", "--dry_run"])
    assert mpirun[:2] == ["mpirun", "--allow-run-as-root"]
    assert mpirun[2:4] == ["-np", "2"]
    assert mpirun[-4:] == ["python3", "-m", "moduleperf", "--dry_run"]

    torchrun = build_torchrun_command(2, ["train.py"])
    assert "--nnodes" in torchrun
    assert torchrun[torchrun.index("--nproc-per-node") + 1] == "2"


def test_rank_detection_from_mpi_style_env():
    info = detect_rank_info(
        {
            "OMPI_COMM_WORLD_RANK": "1",
            "OMPI_COMM_WORLD_SIZE": "4",
            "OMPI_COMM_WORLD_LOCAL_RANK": "1",
        }
    )
    assert info.rank == 1
    assert info.world_size == 4
    assert info.local_rank == 1
    assert detect_rank_info({}).world_size == 1


def test_duplicate_case_ids_across_input_files_fail_with_sources(tmp_path):
    smoke = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe.csv"
    with open(smoke, newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    paths = []
    for name in ("first.csv", "second.csv"):
        path = tmp_path / name
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MOE_CSV_COLUMNS))
            writer.writeheader()
            writer.writerow(row)
        paths.append(path)
    with pytest.raises(ValueError, match=r"second\.csv:2: duplicate case_id.*first\.csv:2"):
        load_cases(paths)


def test_case_id_ci_invocation_selects_one_row_before_world_size_validation(tmp_path, capsys):
    smoke = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe.csv"
    with open(smoke, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = dict(rows[0])
    multi_rank = dict(rows[1])
    multi_rank.update(
        {
            "case_id": "moe__inkling2_router_experts_nvfp4__small_ws4_smoke__moe__time",
            "world_size": "4",
            "simulated_parallel": "false",
            "num_tokens": "64",
            "per_rank_num_tokens": "[64, 64, 64, 64]",
            "moe_ep_size": "4",
            "moe_tp_size": "1",
        }
    )
    case_file = tmp_path / "mixed_world_size.csv"
    with open(case_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MOE_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows([selected, multi_rank])

    exit_code = cli.main(
        [
            "--case_file",
            str(case_file),
            "--case_id",
            selected["case_id"],
            "--world_size",
            "1",
            "--output_file",
            str(tmp_path / "results.json"),
            "--dry_run",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["candidate_count"] == 1
    assert payload["candidates"][0]["case_id"] == selected["case_id"]

    with pytest.raises(ValueError, match="case_id 'missing__time' not found"):
        load_cases([case_file], case_id="missing__time")


def test_subprocess_only_multi_rank_invocation_uses_candidate_group_controller(
    monkeypatch, tmp_path
):
    smoke = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe.csv"
    with open(smoke, newline="", encoding="utf-8") as handle:
        row = dict(list(csv.DictReader(handle))[1])
    row.update(
        {
            "case_id": "moe__inkling2_router_experts_nvfp4__small_ws4_smoke__moe__time",
            "world_size": "4",
            "simulated_parallel": "false",
            "num_tokens": "64",
            "per_rank_num_tokens": "[64, 64, 64, 64]",
            "moe_ep_size": "4",
            "moe_tp_size": "1",
        }
    )
    case_file = tmp_path / "ws4.csv"
    with open(case_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MOE_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(row)

    calls = []

    def fake_controller(args, loaded, plan, *, world_size):
        calls.append((args.case_id, len(plan), world_size))
        return 0

    monkeypatch.setattr(cli, "_run_multi_rank_subprocess_controller", fake_controller)
    monkeypatch.setattr(
        cli,
        "_launch_mpirun",
        lambda *args, **kwargs: pytest.fail("outer mpirun is not fresh per candidate"),
    )
    exit_code = cli.main(
        [
            "--case_file",
            str(case_file),
            "--case_id",
            row["case_id"],
            "--world_size",
            "4",
        ]
    )
    assert exit_code == 0
    assert calls == [(row["case_id"], 1, 4)]


def test_initialize_device_from_local_rank_sets_concrete_cuda_device():
    calls = []

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 4

        @staticmethod
        def set_device(index):
            calls.append(index)

    fake_torch = SimpleNamespace(cuda=FakeCuda)
    device = initialize_device_from_local_rank(
        {
            "OMPI_COMM_WORLD_RANK": "3",
            "OMPI_COMM_WORLD_SIZE": "4",
            "OMPI_COMM_WORLD_LOCAL_RANK": "3",
        },
        torch_module=fake_torch,
    )
    assert device == "cuda:3"
    assert calls == [3]

    with pytest.raises(RuntimeError, match="GPU oversubscription"):
        initialize_device_from_local_rank(
            {
                "OMPI_COMM_WORLD_RANK": "4",
                "OMPI_COMM_WORLD_SIZE": "5",
                "OMPI_COMM_WORLD_LOCAL_RANK": "4",
            },
            torch_module=fake_torch,
        )


def test_cli_constructs_run_context_with_concrete_initialized_device(monkeypatch, tmp_path):
    captured = {}

    def fake_execute_plan(plan, ctx, **kwargs):
        captured["device"] = ctx.device
        return {"results": []}

    monkeypatch.setattr(cli, "initialize_device_from_local_rank", lambda **kwargs: "cuda:2")
    monkeypatch.setattr(cli, "execute_plan", fake_execute_plan)
    args = SimpleNamespace(
        nodes=1,
        version_id=None,
        random_seed=0,
        isolation=None,
        work_dir=str(tmp_path),
        output_file=None,
        resume_from=None,
        time_budget_minutes=None,
        checkpoint_every=0,
        per_candidate_timeout_s=None,
        case_file=["unit.csv"],
        launcher="inproc",
    )
    assert cli._run_in_current_process(args, [], [], world_size=1) == 0
    assert captured["device"] == "cuda:2"
