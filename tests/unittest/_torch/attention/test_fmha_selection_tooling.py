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
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPTS_DIR = _REPO_ROOT / "scripts/fmha_selection"
_EXAMPLE_RULES = _SCRIPTS_DIR / "examples/deepseek_r1_sm10x_fmha_rules.json"

__extra_import_path__ = ["~/scripts"]

from fmha_selection import (  # noqa: E402
    benchmark_fmha_candidates,
    detect_fmha_changes,
    extract_fmha_catalog,
    fit_thresholds,
    slurm_benchmark,
    trigger_rule_update,
    validate_rules,
)


def test_extract_fmha_catalog_discovers_registered_libs_and_fallback_group() -> None:
    catalog = extract_fmha_catalog.extract_fmha_catalog(
        _REPO_ROOT, selected_libs=["prims_ts", "cute_dsl_mla", "fallback"]
    )
    libs = catalog["libraries"]
    assert "prims_ts" in libs
    assert "cute_dsl_mla" in libs
    for native_name in ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused"):
        assert native_name in libs
    assert "CuteDslMlaFmha" == libs["cute_dsl_mla"]["class_name"]
    assert "_is_perf_favorable" in libs["cute_dsl_mla"]["selection_symbols"]


def _build_sample_policy_dict(repo_root: Path) -> dict:
    catalog = extract_fmha_catalog.extract_fmha_catalog(repo_root)
    policy_libs = ["prims_ts", "cute_dsl_mla", "fallback"]
    tracked = extract_fmha_catalog.build_tracked_sources_snapshot(repo_root, catalog, policy_libs)
    return {
        "schema_version": 1,
        "name": "deepseek_r1_sm10x_mla_sample",
        "model_target": "deepseek_v3/r1_0528_nvfp4__sm_10x__default",
        "fmha_libs": policy_libs,
        "rules": [
            {
                "id": "sm107_small_batch_short_kv",
                "phase": "generation",
                "priority": 205,
                "when": {
                    "sm_versions": [107],
                    "is_mla": True,
                    "num_heads": [128],
                    "max_generation_batch_size": 8,
                    "max_kv_len": 2048,
                },
                "prefer": ["trtllm_gen", "cute_dsl_mla", "prims_ts"],
                "derived_from": [
                    "tensorrt_llm/_torch/attention/backends/fmha/prims_ts.py::PrimsTSFmha._is_perf_favorable"
                ],
            },
            {
                "id": "sm107_small_batch_long_kv",
                "phase": "generation",
                "priority": 203,
                "when": {
                    "sm_versions": [107],
                    "is_mla": True,
                    "num_heads": [128],
                    "min_generation_seq_len_q": 1,
                    "max_generation_seq_len_q": 1,
                    "max_generation_batch_size": 8,
                    "min_kv_len": 2049,
                },
                "prefer": ["cute_dsl_mla", "prims_ts", "trtllm_gen"],
                "derived_from": [
                    "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py::CuteDslMlaFmha._is_perf_favorable"
                ],
            },
            {
                "id": "sm107_default_prims_ts",
                "phase": "generation",
                "priority": 200,
                "when": {"sm_versions": [107], "is_mla": True},
                "prefer": ["prims_ts", "cute_dsl_mla", "trtllm_gen"],
                "derived_from": [
                    "tensorrt_llm/_torch/attention/backends/fmha/prims_ts.py::PrimsTSFmha._is_perf_favorable"
                ],
            },
        ],
        "tracked_sources": tracked,
    }


def test_validate_rules_accepts_example_and_rejects_broken_rules() -> None:
    if _EXAMPLE_RULES.exists():
        data = json.loads(_EXAMPLE_RULES.read_text(encoding="utf-8"))
    else:
        data = _build_sample_policy_dict(_REPO_ROOT)
    errors, warnings = validate_rules.validate_policy_dict(data, repo_root=_REPO_ROOT)
    assert errors == []
    assert warnings == []

    bad = json.loads(json.dumps(data))
    bad["rules"][0]["prefer"] = ["nonexistent_kernel"]
    bad["rules"][1]["when"]["min_generation_batch_size"] = 128
    bad["rules"][1]["when"]["max_generation_batch_size"] = 32
    bad["rules"][2]["when"]["min_kv_len"] = 8192
    bad["rules"][2]["when"]["max_kv_len"] = 1024
    bad_errors, _ = validate_rules.validate_policy_dict(bad, repo_root=_REPO_ROOT)
    assert any("nonexistent_kernel" in e for e in bad_errors)
    assert any("min_generation_batch_size" in e for e in bad_errors)
    assert any("min_kv_len" in e for e in bad_errors)


def _create_mini_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal copy of backends/fmha + a rule file to test incremental updates safely."""
    mini_root = tmp_path / "repo"
    fmha_dst = mini_root / "tensorrt_llm/_torch/attention/backends/fmha"
    fmha_dst.mkdir(parents=True)
    for filename in (
        "registry.py",
        "prims_ts.py",
        "cute_dsl_mla.py",
        "trtllm_gen.py",
        "flash_mla.py",
        "xqa.py",
        "fmha_v2.py",
        "mmha.py",
        "unfused.py",
    ):
        shutil.copy2(
            _REPO_ROOT / "tensorrt_llm/_torch/attention/backends/fmha" / filename,
            fmha_dst / filename,
        )

    catalog = extract_fmha_catalog.extract_fmha_catalog(mini_root)
    policy_libs = ["prims_ts", "cute_dsl_mla", "fallback"]
    tracked = extract_fmha_catalog.build_tracked_sources_snapshot(mini_root, catalog, policy_libs)
    rule_path = (
        mini_root / "tensorrt_llm/_torch/modeling_v2/models/demo/target__sm_10x/fmha_rules.json"
    )
    rule_path.parent.mkdir(parents=True)
    policy_data = {
        "schema_version": 1,
        "name": "demo_target",
        "model_target": "demo/target__sm_10x",
        "fmha_libs": policy_libs,
        "rules": [
            {
                "id": "sm100_cute_dsl_decode",
                "phase": "generation",
                "priority": 180,
                "when": {
                    "sm_versions": [100],
                    "is_mla": True,
                    "has_fp8_kv_cache": True,
                    "min_generation_batch_size": 64,
                },
                "prefer": ["cute_dsl_mla", "trtllm_gen"],
                "derived_from": [
                    "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py::CuteDslMlaFmha._is_perf_favorable"
                ],
                "rationale": "CuTe DSL threshold at B=64.",
            },
            {
                "id": "sm107_prims_ts_decode",
                "phase": "generation",
                "priority": 200,
                "when": {"sm_versions": [107], "is_mla": True},
                "prefer": ["prims_ts", "trtllm_gen"],
                "derived_from": [
                    "tensorrt_llm/_torch/attention/backends/fmha/prims_ts.py::PrimsTSFmha._is_perf_favorable"
                ],
                "rationale": "PrimTS on SM107.",
            },
        ],
        "tracked_sources": tracked,
    }
    rule_path.write_text(json.dumps(policy_data, indent=2) + "\n", encoding="utf-8")
    return mini_root, rule_path


def test_detect_changes_and_trigger_incremental_agent_end_to_end(tmp_path: Path) -> None:
    mini_root, rule_path = _create_mini_repo(tmp_path)

    # 1. Clean state -> exit 0, no update needed.
    clean_manifest = detect_fmha_changes.detect_changes(mini_root)
    assert clean_manifest["needs_update"] is False
    assert clean_manifest["stale_rule_files"] == 0

    # 2. Mutate ONLY CuteDslMlaFmha._is_perf_favorable (change threshold 64 -> 48).
    cute_file = mini_root / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    original = cute_file.read_text(encoding="utf-8")
    assert "(128, 1): 64," in original
    cute_file.write_text(original.replace("(128, 1): 64,", "(128, 1): 48,", 1), encoding="utf-8")

    # 3. Detector identifies ONLY cute_dsl_mla rule as affected and preserves prims_ts rule!
    stale_manifest = detect_fmha_changes.detect_changes(mini_root)
    assert stale_manifest["needs_update"] is True
    assert stale_manifest["stale_rule_files"] == 1
    impact = stale_manifest["impacts"][0]
    assert impact["affected_libraries"] == ["cute_dsl_mla"]
    assert impact["affected_rule_ids"] == ["sm100_cute_dsl_decode"]
    assert impact["preserved_rule_ids"] == ["sm107_prims_ts_decode"]
    assert impact["changed_sources"][0]["changed_symbols"] == ["CuteDslMlaFmha._is_perf_favorable"]

    # 4. Dry-run trigger exits 2 and writes manifest + prompt artifacts.
    artifacts = tmp_path / "artifacts"
    rc_dry = trigger_rule_update.main(
        [
            "--repo-root",
            str(mini_root),
            "--runner",
            "dry-run",
            "--artifacts-dir",
            str(artifacts),
        ]
    )
    assert rc_dry == 2
    assert (artifacts / "manifest.json").is_file()
    prompt_text = (artifacts / "prompt.md").read_text(encoding="utf-8")
    assert "sm100_cute_dsl_decode" in prompt_text
    assert "sm107_prims_ts_decode" in prompt_text

    # 5. Mock incremental agent updates ONLY the affected rule + tracked_sources.
    mock_agent = tmp_path / "mock_agent.py"
    mock_agent.write_text(
        """
import json, os
from pathlib import Path

manifest = json.loads(Path(os.environ["FMHA_UPDATE_MANIFEST"]).read_text(encoding="utf-8"))
repo_root = Path(os.environ["FMHA_REPO_ROOT"])
for impact in manifest["impacts"]:
    if not impact["stale"]:
        continue
    rf = repo_root / impact["rule_file"]
    policy = json.loads(rf.read_text(encoding="utf-8"))
    for rule in policy["rules"]:
        if rule["id"] in impact["affected_rule_ids"]:
            rule["when"]["min_generation_batch_size"] = 48
            rule["rationale"] = "Updated CuTe DSL threshold from 64 to 48."
    policy["tracked_sources"] = impact["next_tracked_sources"]
    rf.write_text(json.dumps(policy, indent=2) + "\\n", encoding="utf-8")
""".strip()
        + "\n",
        encoding="utf-8",
    )

    rc_cmd = trigger_rule_update.main(
        [
            "--repo-root",
            str(mini_root),
            "--runner",
            "command",
            "--agent-cmd",
            f"{sys.executable} {mock_agent}",
        ]
    )
    assert rc_cmd == 0

    updated = json.loads(rule_path.read_text(encoding="utf-8"))
    assert updated["rules"][0]["when"]["min_generation_batch_size"] == 48
    # Preserved rule is untouched verbatim.
    assert updated["rules"][1] == {
        "id": "sm107_prims_ts_decode",
        "phase": "generation",
        "priority": 200,
        "when": {"sm_versions": [107], "is_mla": True},
        "prefer": ["prims_ts", "trtllm_gen"],
        "derived_from": [
            "tensorrt_llm/_torch/attention/backends/fmha/prims_ts.py::PrimsTSFmha._is_perf_favorable"
        ],
        "rationale": "PrimTS on SM107.",
    }
    # Re-running detector confirms zero remaining drift.
    assert detect_fmha_changes.detect_changes(mini_root)["needs_update"] is False


def test_trigger_verification_fails_if_agent_leaves_stale_tracked_sources(tmp_path: Path) -> None:
    mini_root, _ = _create_mini_repo(tmp_path)
    cute_file = mini_root / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute_file.write_text(cute_file.read_text(encoding="utf-8") + "\n# touch\n", encoding="utf-8")

    # No-op mock agent exits 0 without refreshing tracked_sources -> verification gate must fail.
    rc = trigger_rule_update.main(
        [
            "--repo-root",
            str(mini_root),
            "--runner",
            "command",
            "--agent-cmd",
            f"{sys.executable} -c 'pass'",
        ]
    )
    assert rc == 1


def test_classify_source_change_distinguishes_comment_support_and_kernel_perf() -> None:
    comment_diff = "@@ -1,2 +1,3 @@\n+# clarify split-kv formula\n"
    res_comment = detect_fmha_changes.classify_source_change(
        "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py",
        [],
        comment_diff,
        ["cute_dsl_mla"],
    )
    assert res_comment["categories"] == ["non_functional"]
    assert res_comment["needs_benchmark"] is False

    support_diff = (
        "@@ -10,2 +10,2 @@\n"
        "-        return get_sm_version() in (100,)\n"
        "+        return get_sm_version() in (100, 103)\n"
    )
    res_support = detect_fmha_changes.classify_source_change(
        "tensorrt_llm/_torch/attention/backends/fmha/trtllm_gen.py",
        ["TrtllmGenFmha._is_available"],
        support_diff,
        ["trtllm_gen"],
    )
    assert "support_change" in res_support["categories"]
    assert res_support["needs_benchmark"] is False

    kernel_diff = "@@ -120,2 +120,2 @@\n-        kv_tile = 64\n+        kv_tile = 128  # faster split_kv MMA pipeline\n"
    res_kernel = detect_fmha_changes.classify_source_change(
        "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py",
        ["CuteDslMlaFmha._run_mla_decode"],
        kernel_diff,
        ["cute_dsl_mla"],
    )
    assert "kernel_perf_change" in res_kernel["categories"]
    assert res_kernel["needs_benchmark"] is True
    assert "generation" in res_kernel["affected_phases"]

    cpp_res = detect_fmha_changes.classify_source_change(
        "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp",
        [],
        "@@ -42,1 +42,1 @@\n-    int numWarps = 4;\n+    int numWarps = 8;\n",
        ["trtllm_gen"],
    )
    assert "kernel_perf_change" in cpp_res["categories"]
    assert cpp_res["needs_benchmark"] is True


def test_benchmark_harness_sm_guard_and_binary_search_crossover_refinement(
    tmp_path: Path,
) -> None:
    plan_bundle = {
        "plans": [
            {
                "rule_file": "models/deepseek/fmha_rules.json",
                "policy_name": "deepseek_mla",
                "model_target": "deepseek_v3/r1",
                "sm_versions": [100, 103],
                "changed_libs": ["cute_dsl_mla"],
                "bypass_perf_gates": True,
                "sweeps": [
                    {
                        "phase": "generation",
                        "is_mla": True,
                        "num_heads": 128,
                        "has_fp8_kv_cache": True,
                        "seq_len_q": 1,
                        "kv_seq_lens": [4096],
                        "batch_sizes": [8, 16, 64, 128],
                        "existing_thresholds": [64],
                        "rule_ids": ["sm100_cute_dsl_decode"],
                        "candidate_libs": ["cute_dsl_mla", "trtllm_gen"],
                    }
                ],
            }
        ]
    }

    # Wrong SM version is skipped unless allow_sm_mismatch=True.
    skipped = benchmark_fmha_candidates.run_benchmark_plan(
        plan_bundle,
        repo_root=tmp_path,
        gpu_env={"cuda_available": True, "gpu_name": "H100", "sm_version": 90},
        measure_fn=lambda *_args: {},
    )
    assert skipped["results"][0]["status"] == "skipped_sm_mismatch"

    # Synthetic latency model: trtllm_gen wins for B < 32, cute_dsl_mla wins for B >= 32.
    measured_batches: list[int] = []

    def _synthetic_measure(_sweep: dict, batch_size: int, _kv_len: int) -> dict:
        measured_batches.append(batch_size)
        if batch_size < 32:
            return {
                "trtllm_gen": {"status": "ok", "median_us": 40.0, "std_us": 0.4, "samples": 30},
                "cute_dsl_mla": {"status": "ok", "median_us": 52.0, "std_us": 0.5, "samples": 30},
            }
        return {
            "trtllm_gen": {"status": "ok", "median_us": 110.0, "std_us": 0.8, "samples": 30},
            "cute_dsl_mla": {"status": "ok", "median_us": 82.0, "std_us": 0.6, "samples": 30},
        }

    out = benchmark_fmha_candidates.run_benchmark_plan(
        plan_bundle,
        repo_root=tmp_path,
        gpu_env={"cuda_available": True, "gpu_name": "B200", "sm_version": 100},
        measure_fn=_synthetic_measure,
        refine_crossovers=True,
        max_refine_steps=5,
    )
    assert out["results"][0]["status"] == "ok"
    # Binary search between 16 and 64 must sample intermediate points around 32.
    assert 40 in measured_batches or 32 in measured_batches
    assert any(16 < b < 64 for b in measured_batches)

    fitted = fit_thresholds.fit_benchmark_results(out, min_speedup_pct=3.0, sigma_multiplier=2.0)
    assert fitted["has_actionable_updates"] is True
    prop = fitted["policies"][0]["proposals"][0]
    assert prop["action"] == "update_threshold"
    assert prop["low_batch_lib"] == "trtllm_gen"
    assert prop["high_batch_lib"] == "cute_dsl_mla"
    assert prop["proposed_min_batch_size"] == 32
    assert prop["proposed_max_batch_size_for_low"] == 31
    assert "B200" in prop["evidence_summary"]
    assert "SM100" in prop["evidence_summary"]


def test_fit_thresholds_hysteresis_rejects_noisy_marginal_changes() -> None:
    noisy_results = {
        "git_commit": "abc1234",
        "gpu_environment": {"gpu_name": "B200", "sm_version": 100},
        "results": [
            {
                "rule_file": "models/deepseek/fmha_rules.json",
                "policy_name": "deepseek_mla",
                "model_target": "deepseek_v3/r1",
                "status": "ok",
                "sweeps": [
                    {
                        "phase": "generation",
                        "is_mla": True,
                        "num_heads": 128,
                        "has_fp8_kv_cache": True,
                        "seq_len_q": 1,
                        "existing_thresholds": [64],
                        "rule_ids": ["sm100_cute_dsl_decode"],
                        "points": [
                            {
                                "batch_size": 16,
                                "kv_seq_len": 4096,
                                "libraries": {
                                    "trtllm_gen": {
                                        "status": "ok",
                                        "median_us": 50.0,
                                        "std_us": 2.0,
                                        "samples": 10,
                                    },
                                    "cute_dsl_mla": {
                                        "status": "ok",
                                        "median_us": 50.5,
                                        "std_us": 2.0,
                                        "samples": 10,
                                    },
                                },
                            },
                            {
                                "batch_size": 32,
                                "kv_seq_len": 4096,
                                "libraries": {
                                    "trtllm_gen": {
                                        "status": "ok",
                                        "median_us": 60.5,
                                        "std_us": 2.5,
                                        "samples": 10,
                                    },
                                    "cute_dsl_mla": {
                                        "status": "ok",
                                        "median_us": 60.0,
                                        "std_us": 2.5,
                                        "samples": 10,
                                    },
                                },
                            },
                            {
                                "batch_size": 64,
                                "kv_seq_len": 4096,
                                "libraries": {
                                    "trtllm_gen": {
                                        "status": "ok",
                                        "median_us": 100.8,
                                        "std_us": 3.0,
                                        "samples": 10,
                                    },
                                    "cute_dsl_mla": {
                                        "status": "ok",
                                        "median_us": 100.0,
                                        "std_us": 3.0,
                                        "samples": 10,
                                    },
                                },
                            },
                        ],
                    }
                ],
            }
        ],
    }
    fitted = fit_thresholds.fit_benchmark_results(noisy_results, min_speedup_pct=3.0)
    prop = fitted["policies"][0]["proposals"][0]
    assert prop["action"] == "keep_existing"
    assert prop["significant"] is False


def test_slurm_benchmark_script_rendering_and_dry_run(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({"plans": [{"rule_file": "r.json", "sm_versions": [100]}]}),
        encoding="utf-8",
    )
    output_path = tmp_path / "results.json"
    work_dir = tmp_path / "slurm_work"
    cfg = slurm_benchmark.SlurmBenchmarkConfig(
        partition="fallback_part",
        account="llm_acct",
        container_image="/images/trtllm.sqsh",
        exclude_nodes="4u4g-gen-0097",
        cpus_per_task=8,
        python_executable="/opt/venv/bin/python",
        extra_env={"FLASHINFER_CUBIN_DIR": "/cache/flashinfer"},
        sm_partition_map=slurm_benchmark.parse_sm_partition_map(
            ["sm100=b200_part", "90=h100_part"]
        ),
        dry_run=True,
    )
    info = slurm_benchmark.submit_and_wait_slurm_benchmark(
        tmp_path, plan_path, output_path, work_dir, cfg
    )
    assert info["status"] == "dry_run"
    assert info["partition"] == "b200_part"
    script_text = Path(info["script_path"]).read_text(encoding="utf-8")
    assert "#SBATCH --partition=b200_part" in script_text
    # Slurm stops parsing #SBATCH directives at the first executable line.
    non_blank_lines = [ln for ln in script_text.splitlines() if ln.strip()]
    first_exec_idx = next(idx for idx, ln in enumerate(non_blank_lines) if not ln.startswith("#"))
    assert all(
        idx < first_exec_idx for idx, ln in enumerate(non_blank_lines) if ln.startswith("#SBATCH ")
    )
    assert "#SBATCH --account=llm_acct" in script_text
    assert "#SBATCH --exclude=4u4g-gen-0097" in script_text
    assert "#SBATCH --cpus-per-task=8" in script_text
    assert "--mpi=none" in script_text
    assert "--no-container-mount-home" in script_text
    assert "--container-image /images/trtllm.sqsh" in script_text
    assert "SLURM_|PMIX_|PMI_|OMPI_" in script_text
    assert "/usr/local/cuda/lib64/libnvrtc.so" in script_text
    assert "export TRTLLM_FMHA_BYPASS_PERF_GATE=1" in script_text
    assert "export FLASHINFER_CUBIN_DIR=/cache/flashinfer" in script_text
    assert "/opt/venv/bin/python" in script_text
    assert "benchmark_fmha_candidates.py" in script_text

    # Opting out of hardening flags omits them cleanly.
    opt_out_cfg = slurm_benchmark.SlurmBenchmarkConfig(
        container_image="/images/trtllm.sqsh",
        no_container_mount_home=False,
        mpi_mode=None,
        strip_mpi_env=False,
        preload_cuda_nvrtc=False,
        dry_run=True,
    )
    opt_out_script = slurm_benchmark.render_sbatch_script(
        tmp_path, plan_path, output_path, work_dir, opt_out_cfg
    )
    assert "--mpi=" not in opt_out_script
    assert "--no-container-mount-home" not in opt_out_script
    assert "PMIX_" not in opt_out_script
    assert "libnvrtc.so" not in opt_out_script


def test_slurm_benchmark_ssh_host_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert slurm_benchmark.parse_env_vars(["FOO=bar=baz", "X=1"]) == {
        "FOO": "bar=baz",
        "X": "1",
    }
    with pytest.raises(ValueError):
        slurm_benchmark.parse_env_vars(["1BAD=val"])

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({"plans": [{"rule_file": "r.json", "sm_versions": [100]}]}),
        encoding="utf-8",
    )
    output_path = tmp_path / "results.json"
    work_dir = tmp_path / "slurm_work"
    sentinel_path = work_dir / "fmha-rule-bench.done"

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, cwd=None, capture_output=True, text=True, check=False):
        seen_cmds.append(list(cmd))
        remote_str = cmd[-1]
        if "sbatch" in remote_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="987654\n", stderr="")
        if "squeue" in remote_str:
            output_path.write_text(json.dumps({"results": []}), encoding="utf-8")
            sentinel_path.write_text("0\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="RUNNING\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(slurm_benchmark.subprocess, "run", fake_run)
    cfg = slurm_benchmark.SlurmBenchmarkConfig(
        ssh_host="dlcluster",
        partition="b100_preprod",
        poll_interval_sec=0.01,
        timeout_sec=5.0,
    )
    info = slurm_benchmark.submit_and_wait_slurm_benchmark(
        tmp_path, plan_path, output_path, work_dir, cfg
    )
    assert info["status"] == "completed"
    assert info["job_id"] == "987654"
    assert info["ssh_host"] == "dlcluster"
    assert len(seen_cmds) >= 2
    assert seen_cmds[0][:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    assert seen_cmds[0][5] == "dlcluster"
    assert "sbatch --parsable" in seen_cmds[0][6]
    assert "squeue -j 987654" in seen_cmds[1][6]


def test_end_to_end_trigger_with_benchmark_results_updates_threshold(tmp_path: Path) -> None:
    mini_root, rule_path = _create_mini_repo(tmp_path)
    cute_file = mini_root / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    # Simulate an internal kernel optimization (no threshold constant change in Python).
    cute_file.write_text(
        cute_file.read_text(encoding="utf-8")
        + "\n    def _run_mla_decode(self):\n        kv_tile = 128\n        return kv_tile\n",
        encoding="utf-8",
    )

    rel_rule = rule_path.relative_to(mini_root).as_posix()
    bench_results_path = tmp_path / "slurm_results.json"
    bench_results_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "git_commit": "deadbeef",
                "gpu_environment": {"gpu_name": "B200", "sm_version": 100},
                "results": [
                    {
                        "rule_file": rel_rule,
                        "policy_name": "mini_deepseek_mla",
                        "model_target": "deepseek_v3/mini_sm10x",
                        "status": "ok",
                        "sweeps": [
                            {
                                "phase": "generation",
                                "is_mla": True,
                                "num_heads": 128,
                                "has_fp8_kv_cache": True,
                                "seq_len_q": 1,
                                "existing_thresholds": [64],
                                "rule_ids": ["sm100_cute_dsl_decode"],
                                "points": [
                                    {
                                        "batch_size": 16,
                                        "kv_seq_len": 4096,
                                        "libraries": {
                                            "trtllm_gen": {
                                                "status": "ok",
                                                "median_us": 40.0,
                                                "std_us": 0.3,
                                                "samples": 30,
                                            },
                                            "cute_dsl_mla": {
                                                "status": "ok",
                                                "median_us": 50.0,
                                                "std_us": 0.3,
                                                "samples": 30,
                                            },
                                        },
                                    },
                                    {
                                        "batch_size": 32,
                                        "kv_seq_len": 4096,
                                        "libraries": {
                                            "trtllm_gen": {
                                                "status": "ok",
                                                "median_us": 90.0,
                                                "std_us": 0.4,
                                                "samples": 30,
                                            },
                                            "cute_dsl_mla": {
                                                "status": "ok",
                                                "median_us": 65.0,
                                                "std_us": 0.4,
                                                "samples": 30,
                                            },
                                        },
                                    },
                                    {
                                        "batch_size": 64,
                                        "kv_seq_len": 4096,
                                        "libraries": {
                                            "trtllm_gen": {
                                                "status": "ok",
                                                "median_us": 150.0,
                                                "std_us": 0.5,
                                                "samples": 30,
                                            },
                                            "cute_dsl_mla": {
                                                "status": "ok",
                                                "median_us": 100.0,
                                                "std_us": 0.5,
                                                "samples": 30,
                                            },
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    mock_agent = tmp_path / "bench_mock_agent.py"
    mock_agent.write_text(
        """
import json, os
from pathlib import Path

manifest = json.loads(Path(os.environ["FMHA_UPDATE_MANIFEST"]).read_text(encoding="utf-8"))
proposals = json.loads(Path(os.environ["FMHA_THRESHOLD_PROPOSALS"]).read_text(encoding="utf-8"))
repo_root = Path(os.environ["FMHA_REPO_ROOT"])
prop_by_file = {p["rule_file"]: p for p in proposals["policies"]}

for impact in manifest["impacts"]:
    if not impact["stale"]:
        continue
    rf = repo_root / impact["rule_file"]
    policy = json.loads(rf.read_text(encoding="utf-8"))
    pol_props = prop_by_file[impact["rule_file"]]["proposals"]
    for prop in pol_props:
        if prop["action"] == "update_threshold":
            for rule in policy["rules"]:
                if rule["id"] in prop["rule_ids"]:
                    rule["when"]["min_generation_batch_size"] = prop["proposed_min_batch_size"]
                    rule["evidence"] = prop["evidence_summary"]
    policy["tracked_sources"] = impact["next_tracked_sources"]
    rf.write_text(json.dumps(policy, indent=2) + "\\n", encoding="utf-8")
""".strip()
        + "\n",
        encoding="utf-8",
    )

    artifacts_dir = tmp_path / "artifacts"
    rc = trigger_rule_update.main(
        [
            "--repo-root",
            str(mini_root),
            "--benchmark-mode",
            "from-results",
            "--benchmark-results",
            str(bench_results_path),
            "--artifacts-dir",
            str(artifacts_dir),
            "--runner",
            "command",
            "--agent-cmd",
            f"{sys.executable} {mock_agent}",
        ]
    )
    assert rc == 0
    assert (artifacts_dir / "threshold_proposals.json").is_file()

    updated = json.loads(rule_path.read_text(encoding="utf-8"))
    assert updated["rules"][0]["when"]["min_generation_batch_size"] == 32
    assert "B200" in updated["rules"][0]["evidence"]
    # Unaffected rule stays verbatim.
    assert updated["rules"][1]["id"] == "sm107_prims_ts_decode"
    assert detect_fmha_changes.detect_changes(mini_root)["needs_update"] is False


def test_external_dep_mapping_filters_fmha_and_ignores_unrelated():
    libs, deps = detect_fmha_changes.map_external_dep_change_to_libs(
        "requirements.txt",
        "@@ -74,3 +74,3 @@\n-flashinfer-python==0.7.3\n+flashinfer-python==0.8.0\n",
    )
    assert "flashinfer_sparse_mla" in libs
    assert "prims_ts" in libs
    assert deps == ["flashinfer-python"]

    libs_cutlass, deps_cutlass = detect_fmha_changes.map_external_dep_change_to_libs(
        "requirements.txt",
        "@@ -95,3 +95,3 @@\n-nvidia-cutlass-dsl[cu13]==4.8.0\n+nvidia-cutlass-dsl[cu13]==4.9.0\n",
    )
    assert "cute_dsl_mla" in libs_cutlass
    assert "fp4_mla" in libs_cutlass
    assert deps_cutlass == ["nvidia-cutlass-dsl"]

    # Unrelated Python package bump must produce zero false positives.
    libs_unrelated, deps_unrelated = detect_fmha_changes.map_external_dep_change_to_libs(
        "requirements.txt",
        "@@ -10,3 +10,3 @@\n-pydantic==2.10.0\n+pydantic==2.11.0\n",
    )
    assert libs_unrelated == []
    assert deps_unrelated == []

    # Vendor lockfile: flashinfer-prims-ts triggers prims_ts; openengine-proto is ignored.
    vendor_prims_diff = (
        "@@ -15,6 +15,6 @@\n"
        "   flashinfer-prims-ts:\n"
        "     url: https://github.com/yuxianq/flashinfer.git\n"
        "-    commit: 63b7cff139844abde25199a501a6cbfc69bf7819\n"
        "+    commit: deadbeefdeadbeefdeadbeefdeadbeefdeadbeef\n"
    )
    libs_v, deps_v = detect_fmha_changes.map_external_dep_change_to_libs(
        "3rdparty/vendor_sources.lock.yaml", vendor_prims_diff
    )
    assert set(libs_v) == {"prims_ts", "prims_ts_block_sparse"}
    assert deps_v == ["vendor:flashinfer-prims-ts"]

    vendor_unrelated_diff = (
        "@@ -26,5 +26,5 @@\n"
        "   openengine-proto:\n"
        "     url: https://github.com/ai-dynamo/openengine.git\n"
        "-    tag: v0.2.0\n"
        "+    tag: v0.3.0\n"
    )
    assert detect_fmha_changes.map_external_dep_change_to_libs(
        "3rdparty/vendor_sources.lock.yaml", vendor_unrelated_diff
    ) == ([], [])

    # fetch_content.json: flashmla triggers flash_mla; unrelated entry ignored.
    fetch_flashmla_diff = (
        "@@ -70,5 +70,5 @@\n"
        '       "name": "flashmla",\n'
        '-      "git_tag": "v1.0"\n'
        '+      "git_tag": "v1.1"\n'
    )
    assert detect_fmha_changes.map_external_dep_change_to_libs(
        "3rdparty/fetch_content.json", fetch_flashmla_diff
    ) == (["flash_mla"], ["fetch_content:flashmla"])

    fetch_unrelated_diff = (
        "@@ -1,5 +1,5 @@\n"
        '       "name": "googletest",\n'
        '-      "git_tag": "v1.14.0"\n'
        '+      "git_tag": "v1.15.0"\n'
    )
    assert detect_fmha_changes.map_external_dep_change_to_libs(
        "3rdparty/fetch_content.json", fetch_unrelated_diff
    ) == ([], [])


def test_external_dep_git_diff_triggers_benchmark_plan_without_false_positives(tmp_path: Path):
    import subprocess

    mini_root, _ = _create_mini_repo(tmp_path)
    req_file = mini_root / "requirements.txt"
    req_file.write_text(
        "pydantic==2.10.0\nnvidia-cutlass-dsl[cu13]==4.8.0\n",
        encoding="utf-8",
    )

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=mini_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    _git("init")
    _git("add", ".")
    _git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init")
    base_sha = _git("rev-parse", "HEAD")

    # Commit 1: unrelated dependency bump -> zero FMHA drift, zero benchmark plan.
    req_file.write_text(
        "pydantic==2.11.0\nnvidia-cutlass-dsl[cu13]==4.8.0\n",
        encoding="utf-8",
    )
    _git("add", "requirements.txt")
    _git(
        "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "bump pydantic"
    )
    unrelated_sha = _git("rev-parse", "HEAD")

    m_unrelated = detect_fmha_changes.detect_changes(mini_root, base=base_sha, head=unrelated_sha)
    assert m_unrelated["needs_update"] is False
    assert m_unrelated["needs_benchmark"] is False
    assert m_unrelated["watched_git_changed_files"] == []

    # Commit 2: nvidia-cutlass-dsl upgrade -> flags cute_dsl_mla & prims_ts + emits benchmark plan.
    req_file.write_text(
        "pydantic==2.11.0\nnvidia-cutlass-dsl[cu13]==4.9.0\n",
        encoding="utf-8",
    )
    _git("add", "requirements.txt")
    _git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        "bump cutlass-dsl",
    )
    cutlass_sha = _git("rev-parse", "HEAD")

    m_cutlass = detect_fmha_changes.detect_changes(mini_root, base=unrelated_sha, head=cutlass_sha)
    assert m_cutlass["needs_update"] is True
    assert m_cutlass["needs_benchmark"] is True
    assert m_cutlass["watched_git_changed_files"] == ["requirements.txt"]
    impact = m_cutlass["impacts"][0]
    assert set(impact["affected_libraries"]) == {"cute_dsl_mla", "prims_ts"}
    assert len(impact["external_dep_changes"]) == 1
    assert impact["external_dep_changes"][0]["external_deps"] == ["nvidia-cutlass-dsl"]
    assert impact["benchmark_plan"] is not None
    assert set(impact["benchmark_plan"]["changed_libs"]) == {"cute_dsl_mla", "prims_ts"}


def test_trigger_rule_update_renders_sync_pr_body(tmp_path: Path):
    mini_root, _ = _create_mini_repo(tmp_path)
    cute_path = mini_root / "tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py"
    cute_path.write_text(
        cute_path.read_text(encoding="utf-8").replace("(128, 1): 64,", "(128, 1): 32,", 1),
        encoding="utf-8",
    )

    pr_body_path = tmp_path / "pr_body.md"
    rc = trigger_rule_update.main(
        [
            "--repo-root",
            str(mini_root),
            "--runner",
            "dry-run",
            "--pr-body-output",
            str(pr_body_path),
        ]
    )
    assert rc == 2
    body = pr_body_path.read_text(encoding="utf-8")
    assert "## Summary" in body
    assert "## Affected Rules & Preserved Rules" in body
    assert "sm100_cute_dsl_decode" in body
    assert "## Simulated Decision Tables" in body
    assert "## Review Checklist" in body


def test_github_workflow_fmha_rules_sync_structure():
    yaml = pytest.importorskip("yaml")
    workflow_path = _REPO_ROOT / ".github" / "workflows" / "fmha-rules-sync.yml"
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

    # PyYAML parses top-level YAML key `on:` as boolean True under YAML 1.1.
    triggers = data.get("on") or data.get(True)
    assert triggers is not None
    for event in ("pull_request", "push"):
        paths = triggers[event]["paths"]
        assert "requirements.txt" in paths
        assert "3rdparty/vendor_sources.lock.yaml" in paths
        assert "3rdparty/fetch_content.json" in paths
        assert "tensorrt_llm/_torch/attention/backends/prims_ts/**" in paths

    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert {"runner", "benchmark_mode", "benchmark_results_path", "create_pr"} <= set(
        dispatch_inputs.keys()
    )

    # Top-level permissions stay least-privilege read-only; PR creation job holds scoped write perms.
    assert data["permissions"] == {"contents": "read", "pull-requests": "read"}
    jobs = data["jobs"]
    assert "detect-and-sync-fmha-rules" in jobs
    assert "open-sync-pr" in jobs
    assert jobs["open-sync-pr"]["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
    }

    raw_text = workflow_path.read_text(encoding="utf-8")
    assert "--benchmark-plan-output fmha_sync_artifacts/benchmark_plan.json" in raw_text
    assert "--pr-body-output fmha_sync_artifacts/pr_body.md" in raw_text
    assert "commit -s" in raw_text


def test_real_modeling_v2_target_rule_auto_discovery_and_validation(tmp_path: Path):
    catalog = extract_fmha_catalog.extract_fmha_catalog(_REPO_ROOT)
    discovered = detect_fmha_changes.discover_rule_files(_REPO_ROOT, include_examples=False)
    for policy_path in discovered:
        policy_data = json.loads(policy_path.read_text(encoding="utf-8"))
        errors, warnings = validate_rules.validate_policy_dict(
            policy_data,
            repo_root=_REPO_ROOT,
            catalog=catalog,
        )
        assert errors == []
        assert warnings == []

    manifest = detect_fmha_changes.detect_changes(_REPO_ROOT, include_examples=False)
    assert manifest["needs_update"] is False

    # Always verify end-to-end target auto-discovery and validation on an isolated mini repo.
    mini_root, mini_rule = _create_mini_repo(tmp_path)
    mini_discovered = detect_fmha_changes.discover_rule_files(mini_root, include_examples=False)
    assert mini_discovered == [mini_rule]
    mini_errors, mini_warnings = validate_rules.validate_policy_dict(
        json.loads(mini_rule.read_text(encoding="utf-8")),
        repo_root=mini_root,
        catalog=extract_fmha_catalog.extract_fmha_catalog(mini_root),
    )
    assert mini_errors == []
    assert mini_warnings == []
