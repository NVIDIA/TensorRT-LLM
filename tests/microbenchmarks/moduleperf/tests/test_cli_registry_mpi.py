# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for registry importability, CLI dry-run planning, and MPI helpers."""

from __future__ import annotations

import csv
import json
import os
from contextlib import nullcontext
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
    configure_torchrun_environment,
    detect_rank_info,
    initialize_device_from_local_rank,
    node_count_for_world_size,
    torchrun_launcher_active,
    uniform_layout_for_world_size,
)
from moduleperf.runner.timing import _collect_kernel_breakdown
from moduleperf.specs import MOE_CSV_COLUMNS

pytestmark = pytest.mark.cpu_only


def test_eager_kernel_times_exclude_inclusive_cpu_events():
    events = [
        SimpleNamespace(device_type="cpu", device_time=40, name="aten::linear"),
        SimpleNamespace(device_type="cuda", device_time=20, name="gemm"),
    ]
    profiler = SimpleNamespace(
        profile=lambda **kwargs: nullcontext(SimpleNamespace(events=lambda: events)),
        ProfilerActivity=SimpleNamespace(CUDA="cuda", CPU="cpu"),
        record_function=lambda name: nullcontext(),
    )
    torch = SimpleNamespace(
        profiler=profiler,
        cuda=SimpleNamespace(synchronize=lambda: None),
        autograd=SimpleNamespace(DeviceType=profiler.ProfilerActivity),
        inference_mode=nullcontext,
    )
    data = _collect_kernel_breakdown(lambda: None, torch=torch, l2_buffer=None, iters=1)
    assert data["module_kernels"] == [{"name": "gemm", "count": 1, "_times": [0.02]}]


def test_collect_kernels_requires_explicit_eager(capsys):
    base = ["--case_file", "cases.csv", "--collect_kernels", "--mode"]
    with pytest.raises(SystemExit):
        cli.parse_args([*base, "cuda_graph"])
    assert "requires --mode eager" in capsys.readouterr().err
    args = cli.parse_args([*base, "eager", "--output_file", "out.json"])
    kernel = {"name": "fmha", "_times": [0.01, 0.03]}
    raw = {"kernel_times_ms": {"module_kernels": [kernel]}}
    cli._emit_final_payload(args, {"results": [{"status": "success", "raw_data": raw}]})
    assert "CUDA mean 20.000 us (2 calls): fmha" in capsys.readouterr().out


def test_registry_routes_all_adapters():
    assert adapter_names() == (
        "attention_faked",
        "attention_module",
        "attention_v1",
        "moe_faked",
        "moe_module",
        "moe_v1",
    )
    assert adapter_name_for_impl("moe", "v1_configurable") == "moe_v1"
    assert adapter_name_for_impl("moe", "v2_module") == "moe_module"
    assert adapter_name_for_impl("moe", "v2_faked") == "moe_faked"
    assert adapter_name_for_impl("attention", "v1_gqa") == "attention_v1"
    assert adapter_name_for_impl("attention", "v1_mla") == "attention_v1"
    assert adapter_name_for_impl("attention", "v2_module") == "attention_module"
    assert adapter_name_for_impl("attention", "v2_faked") == "attention_faked"


@pytest.mark.parametrize("name", adapter_names())
def test_registry_imports_adapter_cleanly(name):
    cls = get_adapter_class(name)
    assert cls.__name__.lower().startswith(("moe", "attention"))


def test_smoke_cases_validate_and_expand_without_gpu():
    cases_dir = Path(__file__).resolve().parents[1] / "cases"
    loaded = load_cases(
        [
            cases_dir / "smoke_moe.csv",
            cases_dir / "smoke_attention.csv",
            cases_dir / "smoke_moe_module.csv",
            cases_dir / "smoke_attention_module.csv",
        ]
    )
    plan = build_plan(loaded)
    assert len(plan) == len(loaded)
    payload = dry_run_payload(plan)
    assert payload["candidate_count"] == len(loaded)
    assert {entry["status"] for entry in payload["candidates"]} == {"planned"}
    assert all(entry["candidate_id"].endswith("__time") for entry in payload["candidates"])
    assert {entry["adapter"] for entry in payload["candidates"]} >= {
        "moe_faked",
        "moe_module",
        "moe_v1",
        "attention_module",
        "attention_v1",
    }


@pytest.mark.parametrize(
    ("filename", "recipe", "reason"),
    [
        (
            "faked/deepseek_v41_moe.csv",
            "deepseek_v41_moe_faked",
            "requires the native dep2 eager timing boundary",
        ),
        ("smoke_moe_module.csv", "kimi_k31_moe_faked", "context steps run eagerly in production"),
    ],
)
def test_cli_rejects_cuda_graph_override_for_eager_moe(filename, recipe, reason):
    case_file = Path(__file__).resolve().parents[1] / "cases" / filename
    with case_file.open(newline="") as source:
        case_id = next(row["case_id"] for row in csv.DictReader(source) if row["recipe"] == recipe)
    with pytest.raises(ValueError, match=reason):
        cli.main(
            [
                "--case_file",
                str(case_file),
                "--case_id",
                case_id,
                "--mode",
                "cuda_graph",
                "--dry_run",
            ]
        )


def test_mpi_layout_supports_uniform_multi_node_up_to_ws32():
    assert MpiLayout(world_size=4).validate().ranks_per_node == 4
    layout = MpiLayout(world_size=8, nodes=2, ranks_per_node=4).validate()
    assert (layout.nodes, layout.ranks_per_node) == (2, 4)
    layout = MpiLayout(world_size=32, nodes=8, ranks_per_node=4).validate()
    assert (layout.nodes, layout.ranks_per_node) == (8, 4)
    with pytest.raises(ValueError, match=r"\[1, 32\]"):
        MpiLayout(world_size=33).validate()
    with pytest.raises(ValueError, match="divide evenly"):
        MpiLayout(world_size=5, nodes=2).validate()
    with pytest.raises(ValueError, match=r"nodes \* ranks_per_node == world_size"):
        MpiLayout(world_size=5, nodes=2, ranks_per_node=3).validate()


def test_node_count_arithmetic_is_ceiling_but_torchrun_layout_requires_exact_fill():
    assert [node_count_for_world_size(size, 4) for size in (1, 4, 5, 8, 32)] == [1, 1, 2, 2, 8]
    layout = uniform_layout_for_world_size(8, 4)
    assert (layout.nodes, layout.ranks_per_node) == (2, 4)
    layout = uniform_layout_for_world_size(3, 4)
    assert (layout.nodes, layout.ranks_per_node) == (1, 3)
    with pytest.raises(ValueError, match=r"2 \* 4 != 5"):
        uniform_layout_for_world_size(5, 4)


def test_mpirun_and_torchrun_command_builders():
    mpirun = build_mpirun_command(2, ["python3", "-m", "moduleperf", "--dry_run"])
    assert mpirun[:2] == ["mpirun", "--allow-run-as-root"]
    assert mpirun[2:4] == ["-np", "2"]
    assert mpirun[-4:] == ["python3", "-m", "moduleperf", "--dry_run"]

    torchrun = build_torchrun_command(
        8,
        ["train.py"],
        nodes=2,
        ranks_per_node=4,
        node_rank=1,
        master_addr="gb300-0001",
        master_port=23456,
    )
    assert torchrun[torchrun.index("--nnodes") + 1] == "2"
    assert torchrun[torchrun.index("--nproc-per-node") + 1] == "4"
    assert torchrun[torchrun.index("--node-rank") + 1] == "1"
    assert torchrun[torchrun.index("--master-addr") + 1] == "gb300-0001"
    assert torchrun[torchrun.index("--master-port") + 1] == "23456"
    assert "--standalone" not in torchrun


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


def test_torchrun_rank_wins_over_inherited_slurm_allocation_env():
    env = {
        "SLURM_PROCID": "1",
        "SLURM_NTASKS": "2",
        "SLURM_LOCALID": "0",
        "RANK": "7",
        "WORLD_SIZE": "8",
        "LOCAL_RANK": "3",
    }
    info = detect_rank_info(env)
    assert (info.rank, info.world_size, info.local_rank) == (7, 8, 3)
    assert torchrun_launcher_active(env)


def test_torchrun_environment_marks_trtllm_mpi_disabled(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    info = configure_torchrun_environment()
    assert (info.rank, info.world_size) == (1, 8)
    assert os.environ["TLLM_DISABLE_MPI"] == "1"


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
    smoke = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"
    with open(smoke, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = dict(rows[0])
    multi_rank = next(row for row in rows if row["world_size"] != selected["world_size"])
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
            selected["world_size"],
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
    smoke = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"
    with open(smoke, newline="", encoding="utf-8") as handle:
        row = next(
            dict(item)
            for item in csv.DictReader(handle)
            if item["case_id"] == "moe__inkling2_router_experts__small_tep4__moe_module__time"
        )
    assert (row["world_size"], row["isolation"] or "subprocess") == ("4", "subprocess")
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
