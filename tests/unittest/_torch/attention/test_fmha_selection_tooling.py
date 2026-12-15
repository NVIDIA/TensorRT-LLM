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
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPTS_DIR = _REPO_ROOT / "scripts/fmha_selection"
_EXAMPLE_RULES = _SCRIPTS_DIR / "examples/deepseek_r1_sm10x_fmha_rules.json"

if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import detect_fmha_changes  # noqa: E402
import extract_fmha_catalog  # noqa: E402
import trigger_rule_update  # noqa: E402
import validate_rules  # noqa: E402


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


def test_validate_rules_accepts_example_and_rejects_broken_rules() -> None:
    data = json.loads(_EXAMPLE_RULES.read_text(encoding="utf-8"))
    errors, warnings = validate_rules.validate_policy_dict(data, repo_root=_REPO_ROOT)
    assert errors == []
    assert warnings == []

    bad = json.loads(json.dumps(data))
    bad["rules"][0]["prefer"] = ["nonexistent_kernel"]
    bad["rules"][1]["when"]["min_generation_batch_size"] = 128
    bad["rules"][1]["when"]["max_generation_batch_size"] = 32
    bad_errors, _ = validate_rules.validate_policy_dict(bad, repo_root=_REPO_ROOT)
    assert any("nonexistent_kernel" in e for e in bad_errors)
    assert any("min_generation_batch_size" in e for e in bad_errors)


def _create_mini_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal copy of backends/fmha + a rule file to test incremental updates safely."""
    mini_root = tmp_path / "repo"
    fmha_dst = mini_root / "tensorrt_llm/_torch/attention/backends/fmha"
    fmha_dst.mkdir(parents=True)
    for filename in (
        "registry.py",
        "prims_ts.py",
        "cute_dsl_mla.py",
        "flashinfer_trtllm_gen.py",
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
    policy_libs = ["prims_ts", "cute_dsl_mla", "flashinfer_trtllm_gen", "fallback"]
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
