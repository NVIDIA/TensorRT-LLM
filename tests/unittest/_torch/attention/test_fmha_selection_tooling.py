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
from unittest import mock

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
__extra_import_path__ = ["~/scripts"]

from fmha_selection import (  # noqa: E402
    benchmark_fmha_candidates,
    detect_fmha_changes,
    extract_fmha_catalog,
    install_git_hook,
    slurm_benchmark,
    trigger_perf_table_update,
    update_perf_tables,
    validate_perf_tables,
    watch_and_trigger,
)


def _sample_mla_sig(
    sm_version: int = 100,
    phase: str = "generation",
    has_fp8: bool = True,
) -> dict[str, Any]:
    return {
        "sm_version": sm_version,
        "is_mla": True,
        "num_heads": 128,
        "num_kv_heads": 1 if phase == "generation" else 128,
        "head_dim": 576 if phase == "generation" else 192,
        "v_head_dim": 512 if phase == "generation" else 128,
        "has_fp8_kv_cache": has_fp8,
        "has_fp4_kv_cache": False,
        "q_dtype": "bfloat16",
        "output_dtype": "bfloat16",
        "tokens_per_block": 64,
        "sparse_algorithm": "",
        "phase": phase,
        "seq_len_q": 1 if phase == "generation" else 0,
    }


def _write_perf_table(
    perf_dir: Path,
    sm_version: int,
    backend: str,
    profiles: list[dict[str, Any]],
) -> Path:
    path = perf_dir / f"sm{sm_version}" / f"{backend}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "backend": backend,
        "env_fingerprint": "test-env",
        "profiles": profiles,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _init_mini_fmha_git_repo(tmp_path: Path) -> Path:
    """Create a minimal standalone git repo mimicking TRT-LLM's FMHA backend layout."""
    repo = tmp_path / "repo"
    fmha_dir = repo / "tensorrt_llm/_torch/attention/backends/fmha"
    fmha_dir.mkdir(parents=True)

    (fmha_dir / "registry.py").write_text(
        'DEFAULT_FMHA_LIBS = ("prims_ts", "cute_dsl_mla", "fallback")\n'
        'FMHA_LIB_GROUPS = {"fallback": ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused")}\n',
        encoding="utf-8",
    )
    (fmha_dir / "cute_dsl_mla.py").write_text(
        "from .registry import fmha_lib\n\n"
        '@fmha_lib("cute_dsl_mla")\n'
        "class CuteDslMlaFmha:\n"
        "    compile_cost = FmhaCompileCost.FAST_JIT\n"
        "    supports_mla = True\n"
        "    def _is_supported(self, *args):\n"
        "        return True\n"
        "    def _is_perf_favorable(self, *args):\n"
        "        return True\n"
        "    def run_generation(self, *args):\n"
        "        return 1\n",
        encoding="utf-8",
    )
    (fmha_dir / "prims_ts.py").write_text(
        "from .registry import fmha_lib\n\n"
        '@fmha_lib("prims_ts")\n'
        "class PrimsTSFmha:\n"
        "    compile_cost = FmhaCompileCost.SLOW_JIT\n"
        "    supports_mla = True\n"
        "    def _is_supported(self, *args):\n"
        "        return True\n"
        "    def run_context(self, *args):\n"
        "        return 1\n"
        "    def run_generation(self, *args):\n"
        "        return 2\n",
        encoding="utf-8",
    )
    (fmha_dir / "trtllm_gen.py").write_text(
        "from .registry import fmha_lib\n\n"
        '@fmha_lib("trtllm_gen")\n'
        "class TrtllmGenFmha:\n"
        "    compile_cost = FmhaCompileCost.PREBUILT\n"
        "    def run_generation(self, *args):\n"
        "        return 0\n",
        encoding="utf-8",
    )
    (repo / "requirements.txt").write_text(
        "numpy==1.26.4\nflashinfer-python==0.2.5\nnvidia-cutlass-dsl==4.3.0\n",
        encoding="utf-8",
    )

    perf_dir = fmha_dir / "perf_tables"
    _write_perf_table(
        perf_dir,
        100,
        "cute_dsl_mla",
        [
            {
                "static_signature": _sample_mla_sig(100, "generation"),
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 50.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 120.0},
                ],
            }
        ],
    )
    _write_perf_table(
        perf_dir,
        100,
        "prims_ts",
        [
            {
                "static_signature": _sample_mla_sig(100, "generation"),
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 65.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 100.0},
                ],
            },
            {
                "static_signature": _sample_mla_sig(100, "context"),
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 220.0},
                ],
            },
        ],
    )
    _write_perf_table(
        perf_dir,
        100,
        "fallback",
        [
            {
                "static_signature": _sample_mla_sig(100, "generation"),
                "samples": [
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 45.0},
                    {"batch_size": 32, "kv_len": 4096, "latency_us": 140.0},
                ],
            }
        ],
    )

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )

    _git("init", "-q")
    _git("config", "user.email", "test@nvidia.com")
    _git("config", "user.name", "Test User")
    _git("add", ".")
    _git("commit", "-q", "-m", "Initial FMHA backends and perf tables")
    return repo


def _git_commit_all(repo: Path, msg: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=repo, check=True, capture_output=True)
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def _git_head(repo: Path) -> str:
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


# ---------------------------------------------------------------------------
# 1. Static AST Catalog & Fingerprints
# ---------------------------------------------------------------------------


def test_extract_fmha_catalog_discovers_registered_libs_and_compile_cost() -> None:
    catalog = extract_fmha_catalog.extract_fmha_catalog(
        _REPO_ROOT, selected_libs=["prims_ts", "cute_dsl_mla", "fallback"]
    )
    libs = catalog["libraries"]
    assert "prims_ts" in libs
    assert "cute_dsl_mla" in libs
    for native_name in ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused"):
        assert native_name in libs
    assert libs["cute_dsl_mla"]["class_name"] == "CuteDslMlaFmha"
    assert "_is_perf_favorable" in libs["cute_dsl_mla"]["selection_symbols"]
    assert libs["prims_ts"]["compile_cost"] == "SLOW_JIT"

    fp = extract_fmha_catalog.build_backend_fingerprints(_REPO_ROOT, catalog)
    assert fp["schema_version"] == 1
    assert "cute_dsl_mla" in fp["backends"]
    assert len(fp["backends"]["cute_dsl_mla"]["file_sha256"]) == 64


# ---------------------------------------------------------------------------
# 2. Schema v2 Perf-Table Validation & Winner-Flip Diff Simulation
# ---------------------------------------------------------------------------


def test_validate_perf_tables_accepts_valid_and_rejects_broken(tmp_path: Path) -> None:
    perf_dir = tmp_path / "perf_tables"
    valid_path = _write_perf_table(
        perf_dir,
        100,
        "cute_dsl_mla",
        [
            {
                "static_signature": _sample_mla_sig(100, "generation"),
                "samples": [
                    {"batch_size": 1, "kv_len": 1024, "latency_us": 25.0},
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 50.0},
                    {"batch_size": 1, "kv_len": 16384, "latency_us": 120.0},
                ],
            }
        ],
    )
    errs, warns, summary = validate_perf_tables.validate_perf_table_file(
        valid_path, known_backends={"cute_dsl_mla"}
    )
    assert errs == []
    assert warns == []
    assert summary["samples"] == 3
    assert summary["sm_versions"] == [100]

    # Duplicate coordinate, SM dir mismatch, negative latency, wrong stem.
    broken_path = perf_dir / "sm103" / "wrong_name.json"
    broken_path.parent.mkdir(parents=True, exist_ok=True)
    broken_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "backend": "cute_dsl_mla",
                "profiles": [
                    {
                        "static_signature": _sample_mla_sig(100, "generation"),
                        "samples": [
                            {"batch_size": 1, "kv_len": 1024, "latency_us": 10.0},
                            {"batch_size": 1, "kv_len": 1024, "latency_us": -5.0},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    errs, _, _ = validate_perf_tables.validate_perf_table_file(broken_path)
    joined = "\n".join(errs)
    assert "does not match backend" in joined
    assert "does not match directory" in joined
    assert "positive finite latency_us" in joined
    assert "duplicate sample coordinate" in joined

    # Isolated >5x latency spike triggers warning.
    spike_path = _write_perf_table(
        perf_dir,
        100,
        "prims_ts",
        [
            {
                "static_signature": _sample_mla_sig(100, "generation"),
                "samples": [
                    {"batch_size": 1, "kv_len": 1024, "latency_us": 20.0},
                    {"batch_size": 1, "kv_len": 4096, "latency_us": 500.0},
                    {"batch_size": 1, "kv_len": 16384, "latency_us": 40.0},
                ],
            }
        ],
    )
    errs, warns, _ = validate_perf_tables.validate_perf_table_file(spike_path)
    assert errs == []
    assert len(warns) == 1
    assert "neighbors" in warns[0]


def test_diff_perf_table_dirs_detects_winner_flips(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    new_dir = tmp_path / "new"
    sig = _sample_mla_sig(100, "generation")
    for root, cute_lat in ((base_dir, 120.0), (new_dir, 80.0)):
        _write_perf_table(
            root,
            100,
            "cute_dsl_mla",
            [
                {
                    "static_signature": sig,
                    "samples": [{"batch_size": 32, "kv_len": 4096, "latency_us": cute_lat}],
                }
            ],
        )
        _write_perf_table(
            root,
            100,
            "prims_ts",
            [
                {
                    "static_signature": sig,
                    "samples": [{"batch_size": 32, "kv_len": 4096, "latency_us": 100.0}],
                }
            ],
        )

    diff = validate_perf_tables.diff_perf_table_dirs(base_dir, new_dir)
    assert diff["evaluated_coordinates"] == 1
    assert len(diff["winner_flips"]) == 1
    flip = diff["winner_flips"][0]
    assert flip["old_winner"] == "prims_ts"
    assert flip["new_winner"] == "cute_dsl_mla"
    assert flip["gain_pct"] == 20.0
    md = validate_perf_tables.format_diff_markdown(diff)
    assert "prims_ts" in md and "cute_dsl_mla" in md


# ---------------------------------------------------------------------------
# 3. Incremental Per-Backend Perf-Table Updater & Hysteresis Gating
# ---------------------------------------------------------------------------


def test_update_perf_tables_respects_only_backends_and_hysteresis(tmp_path: Path) -> None:
    perf_dir = tmp_path / "perf_tables"
    sig = _sample_mla_sig(100, "generation")
    cute_path = _write_perf_table(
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
    prims_path = _write_perf_table(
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
    stale_path = _write_perf_table(
        perf_dir,
        100,
        "legacy_deleted",
        [
            {
                "static_signature": sig,
                "samples": [{"batch_size": 1, "kv_len": 4096, "latency_us": 99.0}],
            }
        ],
    )
    prims_before = prims_path.read_text(encoding="utf-8")

    results = {
        "schema_version": 2,
        "metadata": {"sm_version": 100},
        "records": [
            # B=1: 1% delta (50.0 -> 49.5) must be skipped by 3% hysteresis.
            {
                **sig,
                "batch_size": 1,
                "kv_len": 4096,
                "candidates": {
                    "cute_dsl_mla": {"supported": True, "median_us": 49.5, "std_us": 0.2},
                    "prims_ts": {"supported": True, "median_us": 10.0, "std_us": 0.1},
                },
            },
            # B=32: 33% speedup (120.0 -> 80.0) passes hysteresis & flips winner from prims_ts!
            {
                **sig,
                "batch_size": 32,
                "kv_len": 4096,
                "candidates": {
                    "cute_dsl_mla": {"supported": True, "median_us": 80.0, "std_us": 1.0},
                },
            },
            # B=64: brand-new point must always be added.
            {
                **sig,
                "batch_size": 64,
                "kv_len": 4096,
                "candidates": {
                    "cute_dsl_mla": {"supported": True, "median_us": 145.0, "std_us": 1.5},
                },
            },
        ],
    }

    report = update_perf_tables.update_perf_tables_from_results(
        results,
        perf_dir,
        only_backends={"cute_dsl_mla"},
        remove_backends={"legacy_deleted"},
        min_rel_delta=0.03,
        min_sigma=2.0,
    )
    # prims_ts MUST remain byte-for-byte untouched!
    assert prims_path.read_text(encoding="utf-8") == prims_before
    # legacy_deleted removed.
    assert not stale_path.exists()
    assert report["added_samples"] == 1
    assert report["updated_samples"] == 1
    assert report["skipped_hysteresis_samples"] == 1

    updated_cute = json.loads(cute_path.read_text(encoding="utf-8"))
    sample_map = {
        (s["batch_size"], s["kv_len"]): s["latency_us"]
        for s in updated_cute["profiles"][0]["samples"]
    }
    assert sample_map[(1, 4096)] == 50.0
    assert sample_map[(32, 4096)] == 80.0
    assert sample_map[(64, 4096)] == 145.0
    assert len(report["selection_diff"]["winner_flips"]) == 1
    assert report["selection_diff"]["winner_flips"][0]["new_winner"] == "cute_dsl_mla"


# ---------------------------------------------------------------------------
# 4. Semantic Change Detection (Git Diff + External Deps + Fingerprint Drift)
# ---------------------------------------------------------------------------


def test_detect_fmha_changes_git_diff_triage_and_benchmark_plan(tmp_path: Path) -> None:
    repo = _init_mini_fmha_git_repo(tmp_path)
    fmha_dir = repo / "tensorrt_llm/_torch/attention/backends/fmha"
    base_sha = _git_head(repo)

    # 4a. Non-functional comment-only edit -> no update triggered.
    cute_file = fmha_dir / "cute_dsl_mla.py"
    cute_file.write_text(
        cute_file.read_text(encoding="utf-8") + "\n# harmless comment\n", encoding="utf-8"
    )
    head_comment = _git_commit_all(repo, "Comment only")
    manifest_noop = detect_fmha_changes.detect_changes(
        repo, base_ref=base_sha, head_ref=head_comment
    )
    assert manifest_noop["needs_update"] is False
    assert manifest_noop["affected_backends"] == []

    # 4b. Perf-sensitive run_generation edit -> triggers benchmark for cute_dsl_mla only.
    cute_file.write_text(
        cute_file.read_text(encoding="utf-8").replace("return 1", "return 42"), encoding="utf-8"
    )
    head_perf = _git_commit_all(repo, "Optimize CuteDslMlaFmha.run_generation")
    manifest_perf = detect_fmha_changes.detect_changes(
        repo, base_ref=head_comment, head_ref=head_perf
    )
    assert manifest_perf["needs_update"] is True
    assert manifest_perf["needs_benchmark"] is True
    assert len(manifest_perf["affected_backends"]) == 1
    entry = manifest_perf["affected_backends"][0]
    assert entry["table_backend"] == "cute_dsl_mla"
    assert "potential_perf_change" in entry["classifications"]
    assert entry["affected_phases"] == ["generation"]

    catalog = extract_fmha_catalog.extract_fmha_catalog(repo)
    plan = detect_fmha_changes.build_benchmark_plan(
        manifest_perf, fmha_dir / "perf_tables", catalog
    )
    assert plan["needs_benchmark"] is True
    assert len(plan["plans"]) == 1
    assert plan["plans"][0]["sm_version"] == 100
    assert plan["plans"][0]["changed_backends"] == ["cute_dsl_mla"]
    assert plan["plans"][0]["sweeps"][0]["batch_sizes"] == [1, 32]

    # 4c. Native C++ trtllmGen FMHA kernel edit -> maps trtllm_gen -> fallback.json!
    cpp_kernel = repo / "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp"
    cpp_kernel.parent.mkdir(parents=True, exist_ok=True)
    cpp_kernel.write_text("int run_fmha() { return 1; }\n", encoding="utf-8")
    head_cpp = _git_commit_all(repo, "Tune trtllmGen FMHA kernel")
    manifest_cpp = detect_fmha_changes.detect_changes(repo, base_ref=head_perf, head_ref=head_cpp)
    assert manifest_cpp["needs_update"] is True
    assert manifest_cpp["affected_backends"][0]["table_backend"] == "fallback"
    assert "trtllm_gen" in manifest_cpp["affected_backends"][0]["member_backends"]

    # 4d. External dep false-positive filter: bumping numpy does NOT trigger; bumping flashinfer DOES.
    req = repo / "requirements.txt"
    req.write_text(
        req.read_text(encoding="utf-8").replace("numpy==1.26.4", "numpy==2.0.0"), encoding="utf-8"
    )
    head_numpy = _git_commit_all(repo, "Bump numpy")
    manifest_numpy = detect_fmha_changes.detect_changes(
        repo, base_ref=head_cpp, head_ref=head_numpy
    )
    assert manifest_numpy["needs_update"] is False

    req.write_text(
        req.read_text(encoding="utf-8").replace(
            "flashinfer-python==0.2.5", "flashinfer-python==0.3.0"
        ),
        encoding="utf-8",
    )
    head_fi = _git_commit_all(repo, "Bump flashinfer-python")
    manifest_fi = detect_fmha_changes.detect_changes(repo, base_ref=head_numpy, head_ref=head_fi)
    assert manifest_fi["needs_update"] is True
    assert manifest_fi["needs_benchmark"] is True
    fi_tables = {b["table_backend"] for b in manifest_fi["affected_backends"]}
    assert "prims_ts" in fi_tables

    # 4e. Brand-new backend registered -> action=create_perf_table with synthesized sweeps.
    (fmha_dir / "super_mla.py").write_text(
        "from .registry import fmha_lib\n\n"
        '@fmha_lib("super_mla")\n'
        "class SuperMlaFmha:\n"
        "    compile_cost = FmhaCompileCost.PREBUILT\n"
        "    def run_generation(self, *args):\n"
        "        return 7\n",
        encoding="utf-8",
    )
    head_new = _git_commit_all(repo, "Add SuperMlaFmha backend")
    manifest_new = detect_fmha_changes.detect_changes(repo, base_ref=head_fi, head_ref=head_new)
    assert manifest_new["needs_update"] is True
    new_entry = manifest_new["affected_backends"][0]
    assert new_entry["table_backend"] == "super_mla"
    assert new_entry["action"] == "create_perf_table"
    new_plan = detect_fmha_changes.build_benchmark_plan(
        manifest_new, fmha_dir / "perf_tables", extract_fmha_catalog.extract_fmha_catalog(repo)
    )
    assert new_plan["needs_benchmark"] is True
    assert new_plan["plans"][0]["sweeps"][0]["candidate_libs"] == ["super_mla"]


def test_detect_fmha_changes_fingerprint_drift_mode(tmp_path: Path) -> None:
    repo = _init_mini_fmha_git_repo(tmp_path)
    fp_path = repo / "scripts/fmha_selection/backend_fingerprints.json"
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    fp_path.write_text(
        json.dumps(extract_fmha_catalog.build_backend_fingerprints(repo), indent=2),
        encoding="utf-8",
    )
    assert (
        detect_fmha_changes.detect_changes(repo, fingerprints_path=fp_path)["needs_update"] is False
    )

    # Mutate compile_cost without git diff -> fingerprint drift catches compile_cost_change.
    cute_file = repo / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute_file.write_text(
        cute_file.read_text(encoding="utf-8").replace("FAST_JIT", "PREBUILT"), encoding="utf-8"
    )
    drift = detect_fmha_changes.detect_changes(repo, fingerprints_path=fp_path)
    assert drift["needs_update"] is True
    assert drift["needs_benchmark"] is False
    assert drift["affected_backends"][0]["table_backend"] == "cute_dsl_mla"
    assert "compile_cost_change" in drift["affected_backends"][0]["classifications"]


# ---------------------------------------------------------------------------
# 5. End-to-End Benchmark Harness -> Perf-Table Update Pipeline (CPU Mock)
# ---------------------------------------------------------------------------


def test_benchmark_plan_to_update_perf_tables_end_to_end(tmp_path: Path) -> None:
    repo = _init_mini_fmha_git_repo(tmp_path)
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
            # SM103 plan must be skipped on an SM100 GPU.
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

    def fake_measure(_sweep: dict[str, Any], batch: int, _kv: int) -> dict[str, dict[str, Any]]:
        # cute_dsl_mla is faster for batch < 16, slower for batch >= 16 -> triggers binary search!
        cute_us = 40.0 if batch < 16 else 110.0
        prims_us = 70.0 if batch < 16 else 95.0
        return {
            "cute_dsl_mla": {"status": "ok", "median_us": cute_us, "std_us": 0.5, "samples": 10},
            "prims_ts": {"status": "ok", "median_us": prims_us, "std_us": 0.5, "samples": 10},
        }

    bench_out = benchmark_fmha_candidates.run_benchmark_plan(
        plan_bundle,
        repo_root=repo,
        measure_fn=fake_measure,
        gpu_env={"cuda_available": True, "gpu_name": "Mock B200", "sm_version": 100},
        refine_crossovers=True,
        max_refine_steps=3,
    )
    assert bench_out["schema_version"] == 2
    assert len(bench_out["skipped_plans"]) == 1
    measured_batches = {r["batch_size"] for r in bench_out["records"]}
    assert {1, 16, 32}.issubset(measured_batches)

    # Feed results straight into update_perf_tables.py restricted to cute_dsl_mla.
    update_report = update_perf_tables.update_perf_tables_from_results(
        bench_out, perf_dir, only_backends={"cute_dsl_mla"}, min_rel_delta=0.03, min_sigma=2.0
    )
    assert update_report["added_samples"] >= 1
    assert update_report["updated_samples"] >= 1
    errs, _, _ = validate_perf_tables.validate_perf_table_file(perf_dir / "sm100/cute_dsl_mla.json")
    assert errs == []


# ---------------------------------------------------------------------------
# 6. Slurm Benchmark Script Rendering
# ---------------------------------------------------------------------------


def test_slurm_benchmark_partition_routing_and_script_rendering(tmp_path: Path) -> None:
    sm_map = slurm_benchmark.parse_sm_partition_map(["100=b200_part", "sm103=gb300_part"])
    assert sm_map == {100: "b200_part", 103: "gb300_part"}
    env_map = slurm_benchmark.parse_env_vars(["TRTLLM_LOG_LEVEL=INFO"])
    assert env_map == {"TRTLLM_LOG_LEVEL": "INFO"}

    cfg = slurm_benchmark.SlurmBenchmarkConfig(
        account="nv_attn",
        container_image="/images/trtllm.sqsh",
        sm_partition_map=sm_map,
        extra_env=env_map,
    )
    plan_bundle = {"plans": [{"sm_versions": [103], "sweeps": []}]}
    part = slurm_benchmark.resolve_partition_for_plan(plan_bundle, cfg)
    assert part == "gb300_part"

    script = slurm_benchmark.render_sbatch_script(
        tmp_path,
        tmp_path / "plan.json",
        tmp_path / "results.json",
        tmp_path / "work",
        cfg,
        resolved_partition=part,
    )
    assert "#SBATCH --partition=gb300_part" in script
    assert "--mpi=none" in script
    assert "benchmark_fmha_candidates.py" in script
    assert "TRTLLM_LOG_LEVEL" in script


# ---------------------------------------------------------------------------
# 7. Automatic Agent Dispatch, Deduplication, Watcher & Git Hook
# ---------------------------------------------------------------------------


def test_trigger_perf_table_update_command_dedup_and_devin_api(tmp_path: Path) -> None:
    repo = _init_mini_fmha_git_repo(tmp_path)
    base_sha = _git_head(repo)
    cute_file = repo / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute_file.write_text(
        cute_file.read_text(encoding="utf-8").replace("return 1", "return 99"), encoding="utf-8"
    )
    head_sha = _git_commit_all(repo, "Tune CuteDslMlaFmha")

    work_dir = tmp_path / "artifacts"
    state_file = tmp_path / "state.json"
    marker_file = tmp_path / "agent_invoked.txt"

    # Dry-run writes prompt, manifest, plan and exits with code 2.
    rc_dry = trigger_perf_table_update.main(
        [
            "--repo-root",
            str(repo),
            "--base",
            base_sha,
            "--head",
            head_sha,
            "--work-dir",
            str(work_dir),
            "--runner",
            "dry-run",
        ]
    )
    assert rc_dry == 2
    prompt_text = (work_dir / "agent_prompt.md").read_text(encoding="utf-8")
    assert "fmha-perf-table-updater" in prompt_text
    assert "--only-backends cute_dsl_mla" in prompt_text
    assert (work_dir / "benchmark_plan.json").is_file()

    # Custom command runner executes and records state for idempotent deduplication.
    agent_script = tmp_path / "fake_agent.py"
    agent_script.write_text(
        "import os, pathlib\n"
        f"pathlib.Path({str(marker_file)!r}).write_text(os.environ['FMHA_AFFECTED_BACKENDS'])\n",
        encoding="utf-8",
    )
    rc_cmd = trigger_perf_table_update.main(
        [
            "--repo-root",
            str(repo),
            "--base",
            base_sha,
            "--head",
            head_sha,
            "--work-dir",
            str(work_dir),
            "--runner",
            "command",
            "--agent-cmd",
            f"{sys.executable} {agent_script}",
            "--state-file",
            str(state_file),
        ]
    )
    assert rc_cmd == 0
    assert marker_file.read_text(encoding="utf-8") == "cute_dsl_mla"

    # Second run with same state-file skips duplicate dispatch.
    marker_file.unlink()
    rc_dup = trigger_perf_table_update.main(
        [
            "--repo-root",
            str(repo),
            "--base",
            base_sha,
            "--head",
            head_sha,
            "--work-dir",
            str(work_dir),
            "--runner",
            "command",
            "--agent-cmd",
            f"{sys.executable} {agent_script}",
            "--state-file",
            str(state_file),
        ]
    )
    assert rc_dup == 0
    assert not marker_file.exists()

    # Devin API dispatch payload verification (mocked HTTP).
    fake_resp = mock.MagicMock()
    fake_resp.__enter__.return_value.read.return_value = b'{"session_id": "sess_123"}'
    with mock.patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
        api_out = trigger_perf_table_update.dispatch_devin_api(
            "Sync FMHA perf tables", api_key="test-token", title="Test Sync"
        )
    assert api_out["session_id"] == "sess_123"
    req_obj = mock_open.call_args[0][0]
    assert req_obj.get_header("Authorization") == "Bearer test-token"
    assert json.loads(req_obj.data.decode("utf-8"))["idempotent"] is True


def test_watch_and_trigger_poll_once_and_install_git_hook(tmp_path: Path) -> None:
    repo = _init_mini_fmha_git_repo(tmp_path)
    state_file = tmp_path / "watcher_state.json"

    r1 = watch_and_trigger.poll_once(
        repo, ref="HEAD", remote=None, state_file=state_file, runner="dry-run"
    )
    assert r1["status"] == "initialized"

    r2 = watch_and_trigger.poll_once(
        repo, ref="HEAD", remote=None, state_file=state_file, runner="dry-run"
    )
    assert r2["status"] == "unchanged"

    cute_file = repo / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute_file.write_text(
        cute_file.read_text(encoding="utf-8").replace("return 1", "return 5"), encoding="utf-8"
    )
    _git_commit_all(repo, "Update cute_dsl_mla kernel")

    r3 = watch_and_trigger.poll_once(
        repo,
        ref="HEAD",
        remote=None,
        state_file=state_file,
        runner="dry-run",
        work_dir=tmp_path / "watch_out",
    )
    assert r3["status"] == "triggered"
    assert r3["returncode"] == 2
    assert (tmp_path / "watch_out/agent_prompt.md").is_file()

    # Git hook installer creates executable managed hook and protects unmanaged hooks.
    assert install_git_hook.main(["--repo-root", str(repo), "--hook", "post-commit"]) == 0
    hook_path = repo / ".git/hooks/post-commit"
    assert hook_path.is_file()
    assert "trigger_perf_table_update.py" in hook_path.read_text(encoding="utf-8")

    hook_path.write_text("#!/usr/bin/env bash\necho custom\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        install_git_hook.main(["--repo-root", str(repo), "--hook", "post-commit"])
    assert (
        install_git_hook.main(["--repo-root", str(repo), "--hook", "post-commit", "--force"]) == 0
    )


def test_workflow_and_agent_skills_exist_and_reference_valid_scripts() -> None:
    workflow = _REPO_ROOT / ".github/workflows/fmha-selection-sync.yml"
    updater_skill = _REPO_ROOT / ".devin/skills/fmha-perf-table-updater/SKILL.md"
    generator_skill = _REPO_ROOT / ".devin/skills/fmha-perf-table-generator/SKILL.md"

    for p in (workflow, updater_skill, generator_skill):
        assert p.is_file(), f"Missing expected automation artifact: {p}"

    wf_text = workflow.read_text(encoding="utf-8")
    for script in (
        "scripts/fmha_selection/validate_perf_tables.py",
        "scripts/fmha_selection/detect_fmha_changes.py",
        "scripts/fmha_selection/trigger_perf_table_update.py",
    ):
        assert script in wf_text
        assert (_REPO_ROOT / script).is_file()
