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

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
__extra_import_path__ = ["~/scripts"]

from fmha_selection import (  # noqa: E402
    benchmark_fmha_candidates,
    detect_fmha_changes,
    extract_fmha_catalog,
    perf_tables,
    trigger_perf_table_update,
)


def _sample_mla_sig(sm_version: int = 100, phase: str = "generation") -> dict[str, Any]:
    return {
        "sm_version": sm_version,
        "is_mla": True,
        "num_heads": 128,
        "num_kv_heads": 1 if phase == "generation" else 128,
        "head_dim": 576 if phase == "generation" else 192,
        "v_head_dim": 512 if phase == "generation" else 128,
        "has_fp8_kv_cache": True,
        "has_fp4_kv_cache": False,
        "q_dtype": "bfloat16",
        "output_dtype": "bfloat16",
        "tokens_per_block": 64,
        "sparse_algorithm": "",
        "phase": phase,
        "seq_len_q": 1 if phase == "generation" else 0,
    }


def _write_table(perf_dir: Path, sm: int, backend: str, profiles: list[dict[str, Any]]) -> Path:
    path = perf_dir / f"sm{sm}" / f"{backend}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "backend": backend,
                "env_fingerprint": "test",
                "profiles": profiles,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _init_mini_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    fmha_dir = repo / "tensorrt_llm/_torch/attention/backends/fmha"
    fmha_dir.mkdir(parents=True)
    (fmha_dir / "registry.py").write_text(
        'DEFAULT_FMHA_LIBS = ("prims_ts", "cute_dsl_mla", "fallback")\n'
        'FMHA_LIB_GROUPS = {"fallback": ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused")}\n',
        encoding="utf-8",
    )
    (fmha_dir / "cute_dsl_mla.py").write_text(
        '@fmha_lib("cute_dsl_mla")\n'
        "class CuteDslMlaFmha:\n"
        "    compile_cost = FmhaCompileCost.FAST_JIT\n"
        "    def run_generation(self):\n"
        "        return 1\n",
        encoding="utf-8",
    )
    (fmha_dir / "prims_ts.py").write_text(
        '@fmha_lib("prims_ts")\n'
        "class PrimsTSFmha:\n"
        "    compile_cost = FmhaCompileCost.SLOW_JIT\n"
        "    def run_context(self):\n"
        "        return 1\n"
        "    def run_generation(self):\n"
        "        return 2\n",
        encoding="utf-8",
    )
    (repo / "requirements.txt").write_text(
        "numpy==1.26.4\nflashinfer-python==0.2.5\n", encoding="utf-8"
    )

    perf_dir = fmha_dir / "perf_tables"
    sig = _sample_mla_sig(100, "generation")
    _write_table(
        perf_dir,
        100,
        "cute_dsl_mla",
        [
            {
                "static_signature": sig,
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 50.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 120.0},
                ],
            }
        ],
    )
    _write_table(
        perf_dir,
        100,
        "prims_ts",
        [
            {
                "static_signature": sig,
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 65.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 100.0},
                ],
            }
        ],
    )
    for args in (
        ("init", "-q"),
        ("config", "user.email", "test@nvidia.com"),
        ("config", "user.name", "Test User"),
        ("add", "."),
        ("commit", "-q", "-m", "init"),
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    return repo


def _commit(repo: Path, msg: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=repo, check=True, capture_output=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def test_extract_fmha_catalog_discovers_registered_libs_and_compile_cost() -> None:
    catalog = extract_fmha_catalog.extract_fmha_catalog(
        _REPO_ROOT, selected_libs=["prims_ts", "cute_dsl_mla", "fallback"]
    )
    libs = catalog["libraries"]
    assert libs["cute_dsl_mla"]["class_name"] == "CuteDslMlaFmha"
    assert libs["prims_ts"]["compile_cost"] == "SLOW_JIT"
    for native in ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused"):
        assert native in libs


def test_perf_tables_validate_rejects_broken_and_warns_on_spike(tmp_path: Path) -> None:
    perf_dir = tmp_path / "perf_tables"
    sig = _sample_mla_sig(100, "generation")
    good = _write_table(
        perf_dir,
        100,
        "cute_dsl_mla",
        [
            {
                "static_signature": sig,
                "samples": [
                    {"batch_size": 1, "kv_len": 1024, "latency_us": 25.0},
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 50.0},
                ],
            }
        ],
    )
    errs, warns, summary = perf_tables.validate_perf_table_file(
        good, known_backends={"cute_dsl_mla"}
    )
    assert errs == [] and warns == [] and summary["samples"] == 2

    bad = perf_dir / "sm103" / "wrong.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "backend": "cute_dsl_mla",
                "profiles": [
                    {
                        "static_signature": sig,
                        "samples": [
                            {"batch_size": 1, "kv_len": 1024, "latency_us": 10.0},
                            {"batch_size": 1, "kv_len": 1024, "latency_us": -1.0},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    errs, _, _ = perf_tables.validate_perf_table_file(bad)
    joined = "\n".join(errs)
    assert "does not match backend" in joined
    assert "does not match directory" in joined
    assert "duplicate sample coordinate" in joined
    assert "positive finite latency_us" in joined

    spike = _write_table(
        perf_dir,
        100,
        "prims_ts",
        [
            {
                "static_signature": sig,
                "samples": [
                    {"batch_size": 1, "kv_len": 1024, "latency_us": 20.0},
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 500.0},
                    {"batch_size": 1, "kv_len": 16384, "latency_us": 40.0},
                ],
            }
        ],
    )
    errs, warns, _ = perf_tables.validate_perf_table_file(spike)
    assert errs == [] and len(warns) == 1 and "neighbors" in warns[0]


def test_perf_tables_update_isolation_hysteresis_and_winner_flip(tmp_path: Path) -> None:
    perf_dir = tmp_path / "perf_tables"
    sig = _sample_mla_sig(100, "generation")
    cute_path = _write_table(
        perf_dir,
        100,
        "cute_dsl_mla",
        [
            {
                "static_signature": sig,
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 50.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 120.0},
                ],
            }
        ],
    )
    prims_path = _write_table(
        perf_dir,
        100,
        "prims_ts",
        [
            {
                "static_signature": sig,
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 65.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 100.0},
                ],
            }
        ],
    )
    stale = _write_table(
        perf_dir,
        100,
        "deleted_lib",
        [
            {
                "static_signature": sig,
                "samples": [{"batch_size": 1, "kv_len": 4096, "latency_us": 10.0}],
            }
        ],
    )
    prims_before = prims_path.read_text(encoding="utf-8")

    report = perf_tables.update_perf_tables_from_results(
        {
            "schema_version": 2,
            "metadata": {"sm_version": 100},
            "records": [
                {
                    **sig,
                    "batch_size": 1,
                    "kv_len": 4096,
                    "candidates": {
                        "cute_dsl_mla": {"supported": True, "median_us": 49.5, "std_us": 0.2},
                        "prims_ts": {"supported": True, "median_us": 5.0},
                    },
                },
                {
                    **sig,
                    "batch_size": 32,
                    "kv_len": 4096,
                    "candidates": {
                        "cute_dsl_mla": {"supported": True, "median_us": 80.0, "std_us": 1.0}
                    },
                },
                {
                    **sig,
                    "batch_size": 64,
                    "kv_len": 4096,
                    "candidates": {
                        "cute_dsl_mla": {"supported": True, "median_us": 145.0, "std_us": 1.0}
                    },
                },
            ],
        },
        perf_dir,
        only_backends={"cute_dsl_mla"},
        remove_backends={"deleted_lib"},
        min_rel_delta=0.03,
        min_sigma=2.0,
    )
    assert prims_path.read_text(encoding="utf-8") == prims_before
    assert not stale.exists()
    assert (
        report["added_samples"],
        report["updated_samples"],
        report["skipped_hysteresis_samples"],
    ) == (1, 1, 1)
    flips = report["selection_diff"]["winner_flips"]
    assert (
        len(flips) == 1
        and flips[0]["old_winner"] == "prims_ts"
        and flips[0]["new_winner"] == "cute_dsl_mla"
    )
    updated = {
        (s["batch_size"], s["kv_len"]): s["latency_us"]
        for s in json.loads(cute_path.read_text(encoding="utf-8"))["profiles"][0]["samples"]
    }
    assert (
        updated[(1, 4096)] == 50.0 and updated[(32, 4096)] == 80.0 and updated[(64, 4096)] == 145.0
    )


def test_detect_fmha_changes_triage_and_benchmark_plan(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    fmha_dir = repo / "tensorrt_llm/_torch/attention/backends/fmha"
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Non-functional comment edit -> no update.
    cute = fmha_dir / "cute_dsl_mla.py"
    cute.write_text(cute.read_text(encoding="utf-8") + "\n# comment\n", encoding="utf-8")
    c_comment = _commit(repo, "comment")
    assert (
        detect_fmha_changes.detect_changes(repo, base_ref=base, head_ref=c_comment)["needs_update"]
        is False
    )

    # Perf change in run_generation -> cute_dsl_mla generation benchmark plan only.
    cute.write_text(
        cute.read_text(encoding="utf-8").replace("return 1", "return 42"), encoding="utf-8"
    )
    c_perf = _commit(repo, "perf")
    m_perf = detect_fmha_changes.detect_changes(repo, base_ref=c_comment, head_ref=c_perf)
    assert m_perf["needs_benchmark"] is True
    assert m_perf["affected_backends"][0]["table_backend"] == "cute_dsl_mla"
    assert m_perf["affected_backends"][0]["affected_phases"] == ["generation"]
    plan = detect_fmha_changes.build_benchmark_plan(
        m_perf, fmha_dir / "perf_tables", extract_fmha_catalog.extract_fmha_catalog(repo)
    )
    assert plan["plans"][0]["changed_backends"] == ["cute_dsl_mla"]
    assert plan["plans"][0]["sweeps"][0]["batch_sizes"] == [1, 32]

    # Native C++ trtllmGen kernel -> fallback.json.
    cpp = repo / "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp"
    cpp.parent.mkdir(parents=True, exist_ok=True)
    cpp.write_text("int f() { return 1; }\n", encoding="utf-8")
    c_cpp = _commit(repo, "cpp")
    m_cpp = detect_fmha_changes.detect_changes(repo, base_ref=c_perf, head_ref=c_cpp)
    assert m_cpp["affected_backends"][0]["table_backend"] == "fallback"

    # External dep false-positive filter: numpy ignored, flashinfer-python triggers prims_ts.
    req = repo / "requirements.txt"
    req.write_text(
        req.read_text(encoding="utf-8").replace("numpy==1.26.4", "numpy==2.0.0"), encoding="utf-8"
    )
    c_np = _commit(repo, "numpy")
    assert (
        detect_fmha_changes.detect_changes(repo, base_ref=c_cpp, head_ref=c_np)["needs_update"]
        is False
    )

    req.write_text(
        req.read_text(encoding="utf-8").replace(
            "flashinfer-python==0.2.5", "flashinfer-python==0.3.0"
        ),
        encoding="utf-8",
    )
    c_fi = _commit(repo, "flashinfer")
    m_fi = detect_fmha_changes.detect_changes(repo, base_ref=c_np, head_ref=c_fi)
    assert "prims_ts" in {b["table_backend"] for b in m_fi["affected_backends"]}

    # Brand-new backend -> action=create_perf_table with synthesized sweeps.
    (fmha_dir / "super_mla.py").write_text(
        '@fmha_lib("super_mla")\nclass SuperMlaFmha:\n    def run_generation(self):\n        return 1\n',
        encoding="utf-8",
    )
    c_new = _commit(repo, "new backend")
    m_new = detect_fmha_changes.detect_changes(repo, base_ref=c_fi, head_ref=c_new)
    assert m_new["affected_backends"][0]["action"] == "create_perf_table"


def test_benchmark_to_perf_tables_end_to_end(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    perf_dir = repo / "tensorrt_llm/_torch/attention/backends/fmha/perf_tables"
    sig = _sample_mla_sig(100, "generation")
    plan_bundle = {
        "schema_version": 2,
        "plans": [
            {
                "sm_version": 100,
                "sm_versions": [100],
                "changed_backends": ["cute_dsl_mla"],
                "sweeps": [
                    {
                        **sig,
                        "candidate_libs": ["cute_dsl_mla", "prims_ts"],
                        "batch_sizes": [1, 32],
                        "kv_lens": [4096],
                    }
                ],
            },
            {
                "sm_version": 103,
                "sm_versions": [103],
                "changed_backends": ["cute_dsl_mla"],
                "sweeps": [
                    {
                        **sig,
                        "sm_version": 103,
                        "candidate_libs": ["cute_dsl_mla"],
                        "batch_sizes": [1],
                        "kv_lens": [4096],
                    }
                ],
            },
        ],
    }

    def fake_measure(_sweep: dict[str, Any], b: int, _kv: int) -> dict[str, dict[str, Any]]:
        return {
            "cute_dsl_mla": {
                "status": "ok",
                "median_us": 40.0 if b < 16 else 110.0,
                "std_us": 0.5,
                "samples": 10,
            },
            "prims_ts": {
                "status": "ok",
                "median_us": 70.0 if b < 16 else 95.0,
                "std_us": 0.5,
                "samples": 10,
            },
        }

    bench = benchmark_fmha_candidates.run_benchmark_plan(
        plan_bundle,
        repo_root=repo,
        measure_fn=fake_measure,
        gpu_env={"cuda_available": True, "gpu_name": "Mock B200", "sm_version": 100},
        max_refine_steps=3,
    )
    assert bench["schema_version"] == 2 and len(bench["skipped_plans"]) == 1
    assert {1, 16, 32}.issubset({r["batch_size"] for r in bench["records"]})

    report = perf_tables.update_perf_tables_from_results(
        bench, perf_dir, only_backends={"cute_dsl_mla"}
    )
    assert report["added_samples"] >= 1 and report["updated_samples"] >= 1
    errs, _, _ = perf_tables.validate_perf_table_file(perf_dir / "sm100/cute_dsl_mla.json")
    assert errs == []


def test_trigger_perf_table_update_dispatch_dedup_and_devin_api(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    cute = repo / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute.write_text(
        cute.read_text(encoding="utf-8").replace("return 1", "return 99"), encoding="utf-8"
    )
    head = _commit(repo, "tune")

    work_dir = tmp_path / "artifacts"
    state_file = tmp_path / "state.json"
    marker = tmp_path / "invoked.txt"

    assert (
        trigger_perf_table_update.main(
            [
                "--repo-root",
                str(repo),
                "--base",
                base,
                "--head",
                head,
                "--work-dir",
                str(work_dir),
                "--runner",
                "dry-run",
            ]
        )
        == 2
    )
    prompt = (work_dir / "agent_prompt.md").read_text(encoding="utf-8")
    assert "fmha-perf-table-updater" in prompt and "--only-backends cute_dsl_mla" in prompt

    agent_py = tmp_path / "agent.py"
    agent_py.write_text(
        f"import os, pathlib\npathlib.Path({str(marker)!r}).write_text(os.environ['FMHA_AFFECTED_BACKENDS'])\n",
        encoding="utf-8",
    )
    cmd_args = [
        "--repo-root",
        str(repo),
        "--base",
        base,
        "--head",
        head,
        "--work-dir",
        str(work_dir),
        "--runner",
        "command",
        "--agent-cmd",
        f"{sys.executable} {agent_py}",
        "--state-file",
        str(state_file),
    ]
    assert trigger_perf_table_update.main(cmd_args) == 0
    assert marker.read_text(encoding="utf-8") == "cute_dsl_mla"

    # Duplicate trigger skipped by state file.
    marker.unlink()
    assert trigger_perf_table_update.main(cmd_args) == 0
    assert not marker.exists()

    cmd = trigger_perf_table_update.build_runner_command(
        "devin-cli", prompt="sync", prompt_path=work_dir / "agent_prompt.md"
    )
    assert cmd == [
        "devin",
        "--permission-mode",
        "autonomous",
        "--prompt-file",
        str(work_dir / "agent_prompt.md"),
        "-p",
    ]


def test_trigger_watch_mode_polls_remote_and_retries_on_failure(tmp_path: Path) -> None:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    seed = _init_mini_repo(tmp_path)
    subprocess.run(["git", "branch", "-M", "main"], cwd=seed, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=seed, check=True)
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=seed, check=True)

    watch_repo = tmp_path / "watch_checkout"
    subprocess.run(["git", "clone", "-b", "main", "-q", str(bare), str(watch_repo)], check=True)

    work_dir = tmp_path / "watch_artifacts"
    state_file = work_dir / "watch_state.json"
    invoked = tmp_path / "watch_invoked.txt"
    agent_ok = tmp_path / "agent_ok.py"
    agent_ok.write_text(
        f"import os, pathlib\npathlib.Path({str(invoked)!r}).write_text(os.environ['FMHA_AFFECTED_BACKENDS'])\n",
        encoding="utf-8",
    )

    # 1. Initial poll sets baseline without dispatching.
    assert (
        trigger_perf_table_update.main(
            [
                "--repo-root",
                str(watch_repo),
                "--watch",
                "--once",
                "--remote",
                "origin",
                "--branch",
                "main",
                "--work-dir",
                str(work_dir),
                "--state-file",
                str(state_file),
                "--runner",
                "command",
                "--agent-cmd",
                f"{sys.executable} {agent_ok}",
            ]
        )
        == 0
    )
    assert not invoked.exists()

    # 2. Non-FMHA push advances state without dispatching.
    (seed / "README.md").write_text("docs\n", encoding="utf-8")
    _commit(seed, "docs")
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=seed, check=True)
    assert (
        trigger_perf_table_update.watch_poll_once(
            watch_repo,
            remote="origin",
            branch="main",
            runner="command",
            work_dir=work_dir,
            state_file=state_file,
            agent_cmd=f"{sys.executable} {agent_ok}",
        )
        == "advanced_no_change"
    )
    assert not invoked.exists()

    # 3. FMHA perf push: failed runner must NOT advance last_seen_sha so next poll retries.
    cute = seed / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute.write_text(
        cute.read_text(encoding="utf-8").replace("return 1", "return 77"), encoding="utf-8"
    )
    _commit(seed, "optimize cute_dsl_mla")
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=seed, check=True)

    with pytest.raises(RuntimeError, match="exited with status 1"):
        trigger_perf_table_update.watch_poll_once(
            watch_repo,
            remote="origin",
            branch="main",
            runner="command",
            work_dir=work_dir,
            state_file=state_file,
            agent_cmd=f"{sys.executable} -c 'import sys; sys.exit(1)'",
        )

    # 4. Retry succeeds, syncs checkout, dispatches runner, and advances state.
    status = trigger_perf_table_update.watch_poll_once(
        watch_repo,
        remote="origin",
        branch="main",
        runner="command",
        work_dir=work_dir,
        state_file=state_file,
        agent_cmd=f"{sys.executable} {agent_ok}",
        sync_checkout=True,
    )
    assert status == "dispatched"
    assert invoked.read_text(encoding="utf-8") == "cute_dsl_mla"
    assert (
        trigger_perf_table_update.watch_poll_once(
            watch_repo,
            remote="origin",
            branch="main",
            runner="command",
            work_dir=work_dir,
            state_file=state_file,
            agent_cmd=f"{sys.executable} {agent_ok}",
        )
        == "up_to_date"
    )


def test_detect_cute_dsl_mla_autotuner_and_kernel_paths(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    custom_ops = repo / "tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py"
    custom_ops.parent.mkdir(parents=True, exist_ok=True)
    custom_ops.write_text(
        "IS_CUTLASS_DSL_AVAILABLE = True\n"
        "if IS_CUTLASS_DSL_AVAILABLE:\n"
        "    class CuteDSLGroupedGemmRunner:\n"
        "        def get_valid_tactics(self):\n"
        "            return [(128, 128)]\n"
        "\n"
        "    class CuteDSLNVMlaDecodeBlackwellRunner:\n"
        "        def get_valid_tactics(self):\n"
        "            return [((128, 128), (128, 256), 1, False)]\n"
        "\n"
        "    def cute_dsl_mla_decode_fp8_blackwell(q):\n"
        "        return q\n",
        encoding="utf-8",
    )
    mla_kernel = repo / "tensorrt_llm/_torch/attention/kernels/blackwell/mla/mla_decode_fp8.py"
    mla_kernel.parent.mkdir(parents=True, exist_ok=True)
    mla_kernel.write_text("def launch_mla_fp8():\n    return 1\n", encoding="utf-8")
    c0 = _commit(repo, "add cute dsl mla runner and kernel")

    # Unrelated op inside cute_dsl_custom_ops.py -> ignored (zero false positives).
    custom_ops.write_text(
        custom_ops.read_text(encoding="utf-8").replace("[(128, 128)]", "[(128, 256)]"),
        encoding="utf-8",
    )
    c_gemm = _commit(repo, "edit gemm runner")
    assert (
        detect_fmha_changes.detect_changes(repo, base_ref=c0, head_ref=c_gemm)["needs_update"]
        is False
    )

    # AutoTuner tactic edit inside CuteDSLNVMlaDecodeBlackwellRunner -> cute_dsl_mla generation.
    custom_ops.write_text(
        custom_ops.read_text(encoding="utf-8").replace(
            "[((128, 128), (128, 256), 1, False)]",
            "[((128, 128), (128, 256), 1, False), ((128, 128), (128, 256), 1, True)]",
        ),
        encoding="utf-8",
    )
    c_tactic = _commit(repo, "add persistent tactic")
    m_tactic = detect_fmha_changes.detect_changes(repo, base_ref=c_gemm, head_ref=c_tactic)
    assert m_tactic["needs_benchmark"] is True
    assert len(m_tactic["affected_backends"]) == 1
    b_tactic = m_tactic["affected_backends"][0]
    assert b_tactic["table_backend"] == "cute_dsl_mla"
    assert b_tactic["affected_phases"] == ["generation"]
    assert "CuteDSLNVMlaDecodeBlackwellRunner.get_valid_tactics" in b_tactic["changed_symbols"]

    # Custom op entrypoint edit -> cute_dsl_mla generation.
    custom_ops.write_text(
        custom_ops.read_text(encoding="utf-8").replace("return q", "return q * 1"),
        encoding="utf-8",
    )
    c_op = _commit(repo, "edit mla decode op")
    m_op = detect_fmha_changes.detect_changes(repo, base_ref=c_tactic, head_ref=c_op)
    assert m_op["needs_benchmark"] is True
    assert m_op["affected_backends"][0]["changed_symbols"] == ["cute_dsl_mla_decode_fp8_blackwell"]

    # Comment-only kernel edit -> ignored; functional kernel edit -> cute_dsl_mla generation.
    mla_kernel.write_text(mla_kernel.read_text(encoding="utf-8") + "# note\n", encoding="utf-8")
    c_k_comment = _commit(repo, "kernel comment")
    assert (
        detect_fmha_changes.detect_changes(repo, base_ref=c_op, head_ref=c_k_comment)[
            "needs_update"
        ]
        is False
    )

    mla_kernel.write_text(
        mla_kernel.read_text(encoding="utf-8").replace("return 1", "return 2"), encoding="utf-8"
    )
    c_k_perf = _commit(repo, "kernel perf")
    m_k = detect_fmha_changes.detect_changes(repo, base_ref=c_k_comment, head_ref=c_k_perf)
    assert m_k["needs_benchmark"] is True
    assert m_k["affected_backends"][0]["table_backend"] == "cute_dsl_mla"
    assert m_k["affected_backends"][0]["affected_phases"] == ["generation"]


def test_benchmark_autotuner_single_pass_prewarm_and_fixed_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Fixed pool geometry stays identical across all (B, KV) points in a sweep.
    geom_small = benchmark_fmha_candidates._resolve_pool_geometry(
        batch_size=1,
        kv_seq_len=1024,
        seq_len_q=1,
        is_generation=True,
        tokens_per_block=64,
        pool_max_batch_size=64,
        pool_max_kv_len=16384,
    )
    geom_large = benchmark_fmha_candidates._resolve_pool_geometry(
        batch_size=64,
        kv_seq_len=16384,
        seq_len_q=1,
        is_generation=True,
        tokens_per_block=64,
        pool_max_batch_size=64,
        pool_max_kv_len=16384,
    )
    assert geom_small == geom_large

    # 2. _maybe_prewarm_autotuner only runs when requested and backend uses AutoTuner.
    class _AutoTunedFmha:
        uses_autotuner = True

    class _StaticFmha:
        uses_autotuner = False

    calls: list[str] = []

    class _Ctx:
        def __enter__(self) -> None:
            calls.append("enter")

        def __exit__(self, *_exc: Any) -> None:
            calls.append("exit")

    assert (
        benchmark_fmha_candidates._maybe_prewarm_autotuner(
            [_StaticFmha()],
            "prims_ts",
            lambda: calls.append("run"),
            prewarm_autotuner=True,
            autotune_ctx_factory=_Ctx,
        )
        is False
    )
    assert calls == []
    assert (
        benchmark_fmha_candidates._maybe_prewarm_autotuner(
            [_AutoTunedFmha()],
            "cute_dsl_mla",
            lambda: calls.append("run"),
            prewarm_autotuner=True,
            autotune_ctx_factory=_Ctx,
        )
        is True
    )
    assert calls == ["enter", "run", "exit"]

    # 3. run_benchmark_plan fixes pool bounds and prewarms AutoTuner ONCE at max_batch_size.
    repo = _init_mini_repo(tmp_path)
    recorded_calls: list[tuple[int, int, int | None, int | None, bool]] = []

    def _fake_gpu_measure(
        sweep: dict[str, Any],
        batch_size: int,
        kv_seq_len: int,
        *,
        pool_max_batch_size: int | None = None,
        pool_max_kv_len: int | None = None,
        prewarm_autotuner: bool = False,
        **_kwargs: Any,
    ) -> dict[str, dict[str, Any]]:
        recorded_calls.append(
            (batch_size, kv_seq_len, pool_max_batch_size, pool_max_kv_len, prewarm_autotuner)
        )
        return {"cute_dsl_mla": {"status": "ok", "median_us": 10.0 + batch_size * 0.1}}

    monkeypatch.setattr(
        benchmark_fmha_candidates, "measure_candidate_libraries_gpu", _fake_gpu_measure
    )
    plan = {
        "schema_version": 2,
        "plans": [
            {
                "sm_versions": [100],
                "changed_backends": ["cute_dsl_mla"],
                "sweeps": [
                    {
                        **_sample_mla_sig(100, "generation"),
                        "candidate_libs": ["cute_dsl_mla"],
                        "batch_sizes": [1, 8, 64],
                        "kv_lens": [1024, 4096],
                    }
                ],
            }
        ],
    }
    res = benchmark_fmha_candidates.run_benchmark_plan(
        plan,
        repo_root=repo,
        gpu_env={"cuda_available": True, "sm_version": 100},
        refine_crossovers=False,
    )
    assert len(recorded_calls) == 6
    assert all(c[2] == 64 and c[3] == 4096 for c in recorded_calls)
    prewarm_calls = [c for c in recorded_calls if c[4]]
    assert len(prewarm_calls) == 1
    assert recorded_calls[0] == (64, 1024, 64, 4096, True)
    # Output records remain sorted ascending by (kv_len, batch_size).
    assert [(r["kv_len"], r["batch_size"]) for r in res["records"]] == [
        (1024, 1),
        (1024, 8),
        (1024, 64),
        (4096, 1),
        (4096, 8),
        (4096, 64),
    ]

    recorded_calls.clear()
    benchmark_fmha_candidates.run_benchmark_plan(
        plan,
        repo_root=repo,
        gpu_env={"cuda_available": True, "sm_version": 100},
        refine_crossovers=False,
        use_autotuner=False,
    )
    assert all(not c[4] for c in recorded_calls)


def test_workflow_and_skill_reference_valid_scripts() -> None:
    wf = _REPO_ROOT / ".github/workflows/fmha-selection-sync.yml"
    skill = _REPO_ROOT / ".devin/skills/fmha-perf-table-updater/SKILL.md"
    assert wf.is_file() and skill.is_file()
    wf_text = wf.read_text(encoding="utf-8")
    for script in (
        "scripts/fmha_selection/perf_tables.py",
        "scripts/fmha_selection/detect_fmha_changes.py",
        "scripts/fmha_selection/trigger_perf_table_update.py",
    ):
        assert script in wf_text and (_REPO_ROOT / script).is_file()
    assert "tensorrt_llm/_torch/attention/kernels/blackwell/mla/**" in wf_text
    assert "tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py" in wf_text
