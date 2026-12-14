#!/usr/bin/env python3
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
"""Tests for CBTS ModelingV2Rule: per-target and per-family selection, native code included."""

from __future__ import annotations

import fnmatch
import json
import shlex
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage, YAMLIndex, block_matches_stage, parse_stages_from_groovy
from cbts.command import main as main_module
from cbts.rules.base import PRInputs, RuleResult
from cbts.rules.modeling_v2 import ModelingV2Rule, _is_mv2_claim, _kept_entries

pytestmark = pytest.mark.cpu_only

_PY = "tensorrt_llm/_torch/modeling_v2"
_CPP = "cpp/tensorrt_llm/modeling_v2"
_UNIT = "unittest/_torch/modeling_v2 --ignore=unittest/_torch/modeling_v2/comm TIMEOUT (30)"
_COMM = "unittest/_torch/modeling_v2/comm"
_NATIVE_UNIT = "unittest/_torch/modeling_v2/models/glm_moe_dsa/test_modeling_v2_glm_native.py"
_GPT_OSS_TARGET = "gpt_oss_120b__sm_10x__default"
_DEEPSEEK_ACCURACY = (
    "accuracy/modeling_v2/deepseek_v3/target/test_accuracy.py::TestDeepseek::test_gsm8k[tp4]"
)
_GPT_OSS_ACCURACY = (
    f"accuracy/modeling_v2/gpt_oss/{_GPT_OSS_TARGET}/test_accuracy.py::TestGptOss::test_gsm8k[tp1]"
)
_TREE = "unittest/_torch/modeling_v2/test_modeling_v2_routing.py"


@pytest.fixture
def rule(tmp_path) -> ModelingV2Rule:
    yaml_index = YAMLIndex()
    yaml_index.blocks = [
        Block(
            yaml_stem="l0_b300",
            block_index=0,
            condition={},
            tests=[
                "accuracy/test_llm_api_pytorch.py::TestDeepSeekV3Lite::test_nvfp4",
                _UNIT,
                _GPT_OSS_ACCURACY,
            ],
        ),
        Block(
            yaml_stem="l0_gb300_multi_gpus",
            block_index=0,
            condition={},
            tests=[_COMM, _DEEPSEEK_ACCURACY],
        ),
        Block(
            yaml_stem="l0_b200",
            block_index=0,
            condition={},
            tests=[
                _NATIVE_UNIT,
                "unittest/_torch/visual_gen/modeling_v2/catalog/attention/test_modeling_v2_op.py",
                "visual_gen/modeling_v2/minimax_h3/fasth3/test_modeling_v2_target.py",
            ],
        ),
        Block(yaml_stem="l0_cpu", block_index=0, condition={}, tests=["unittest/tools", _TREE]),
    ]
    stages = {
        "DGX_B300-PyTorch-1": Stage("DGX_B300-PyTorch-1", "l0_b300", "x86_64", 1, 4),
        "GB300-4_GPUs-PyTorch-1": Stage(
            "GB300-4_GPUs-PyTorch-1", "l0_gb300_multi_gpus", "aarch64", 1, 1
        ),
        "B200-PyTorch-1": Stage("B200-PyTorch-1", "l0_b200", "x86_64", 1, 1),
        "CPU-Generic-x86-1": Stage("CPU-Generic-x86-1", "l0_cpu", "x86_64", 1, 1),
    }
    for family, target in (
        ("gpt_oss", _GPT_OSS_TARGET),
        ("deepseek_v3", "target"),
        ("glm_moe_dsa", "target"),
        ("kimi_k3_vl", "target"),
    ):
        (tmp_path / _PY / "models" / family / target).mkdir(parents=True)
        (tmp_path / _PY / "models" / family / target / "modeling.py").touch()
        (tmp_path / _PY / "models" / family / "routing.py").write_text(
            f'@routes("Arch")\ndef route(config):\n    from .{target}.modeling import Model\n\n'
            "    return Model\n"
        )
        (tmp_path / "tests/integration/defs/accuracy/modeling_v2" / family / target).mkdir(
            parents=True
        )
    return ModelingV2Rule(yaml_index, stages, repo_root=tmp_path)


def _apply(rule: ModelingV2Rule, *files: str):
    return rule.apply(PRInputs(changed_files=list(files), diffs={}))


def _selected(result) -> set[str]:
    return {
        entry
        for prefixes in result.block_filters.values()
        for entries in prefixes.values()
        for entry in entries
    }


def test_claims_and_families():
    """Python and native modeling_v2 sources are claimed; docs and stock are not.

    A path under models/<family>/ belongs to that family; anything else claimed is
    shared by every family.
    """
    for path in (
        f"{_PY}/models/gpt_oss/gpt_oss_120b__sm_10x__default/csrc/swizzleBlockScales.cu",
        f"{_PY}/models/gpt_oss/csrc/CMakeLists.txt",
        f"{_CPP}/common/namespace.h",
        "cpp/cmake/modules/modeling_v2.cmake",
    ):
        assert _is_mv2_claim(path), path
    for path in (
        f"{_CPP}/README.md",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
        "tensorrt_llm/_torch/pyexecutor/model_loader.py",
        "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/attention/attention.py",
        "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline_registry.py",
    ):
        assert not _is_mv2_claim(path), path


def test_entry_runs_family():
    for entry, runs in (
        ("unittest/_torch/modeling_v2 --ignore=unittest/_torch/modeling_v2/comm", True),
        ("unittest/_torch/modeling_v2/models/gpt_oss/test_x.py::test_y", True),
        ("accuracy/modeling_v2/gpt_oss/t/test_accuracy.py::TestGptOss", True),
        ("unittest/_torch/modeling_v2 --ignore=unittest/_torch/modeling_v2/models", False),
        ("unittest/_torch/modeling_v2/models/gpt_oss_mini", False),
        ("accuracy/modeling_v2/gpt_oss_mini/t/test_accuracy.py", False),
        ("accuracy/modeling_v2/deepseek_v3/t/test_accuracy.py", False),
    ):
        prefixes = {
            "unittest/_torch/modeling_v2/models/gpt_oss",
            "accuracy/modeling_v2/gpt_oss",
        }
        assert bool(_kept_entries([entry], prefixes)) is runs, entry


def test_scope(rule):
    """A target or family change selects what runs its tests, plus the CPU checks.

    Changes union; shared code selects every modeling_v2 entry; a family that no
    entry runs keeps only the CPU checks.
    """
    result = _apply(rule, f"{_PY}/models/gpt_oss/{_GPT_OSS_TARGET}/csrc/k.cu")
    assert result.scope == "modelingv2only" and result.sanity_relevant is False
    assert _selected(result) == {_UNIT, _GPT_OSS_ACCURACY, _TREE}
    result = _apply(
        rule, f"{_PY}/models/deepseek_v3/routing.py", f"{_PY}/models/glm_moe_dsa/csrc/k.cu"
    )
    assert _selected(result) == {_UNIT, _DEEPSEEK_ACCURACY, _NATIVE_UNIT, _TREE}
    result = _apply(rule, f"{_CPP}/common/torchLibrary.h")
    assert _selected(result) == {
        _UNIT,
        _COMM,
        _NATIVE_UNIT,
        _DEEPSEEK_ACCURACY,
        _GPT_OSS_ACCURACY,
        _TREE,
    }
    assert _apply(rule, "tensorrt_llm/_torch/pyexecutor/model_loader.py") is None
    rule.yaml_index.blocks[0].tests.remove(_UNIT)
    result = _apply(rule, f"{_PY}/models/minimax_m3/csrc/attnMega.cu")
    assert result.scope == "modelingv2only"
    assert _selected(result) == {_TREE}


@pytest.mark.parametrize("selector", ["", "::test_import_does_not_allocate_or_read_cuda"])
def test_unrelated_target_keeps_fp4_helper_cpu_guard(rule: ModelingV2Rule, selector: str) -> None:
    guard = (
        "unittest/_torch/modeling_v2/moe/test_modeling_v2_fp4_test_helpers.py"
        f"{selector} TIMEOUT (30)"
    )
    rule.yaml_index.blocks[3].tests.extend(
        [
            guard,
            "unittest/_torch/modeling_v2/moe",
            "unittest/_torch/modeling_v2/moe/ops/test_modeling_v2_fp4_block_scale_moe_runner.py",
        ]
    )
    result = _apply(rule, f"{_PY}/models/gpt_oss/{_GPT_OSS_TARGET}/modeling.py")
    assert _selected(result) == {_UNIT, _GPT_OSS_ACCURACY, _TREE, guard}
    assert "CPU-Generic-x86-1" in result.affected_stages


@pytest.mark.parametrize(
    ("family", "target", "relative", "router_tp"),
    [
        ("minimax_m3", f"minimax_m3_nvfp4__sm_107__tp{tp}", relative, tp)
        for tp in (2, 4, 8)
        for relative in ("modeling.py", "ops/m3_router_gemv.py")
    ]
    + [
        ("minimax_m3", "minimax_m3_nvfp4__sm_103__tp4", "modeling.py", None),
        ("gpt_oss", _GPT_OSS_TARGET, "modeling.py", None),
    ],
)
def test_target_changes_select_target_tests_and_tree_guards(
    rule: ModelingV2Rule,
    tmp_path: Path,
    family: str,
    target: str,
    relative: str,
    router_tp: int | None,
) -> None:
    source = tmp_path / _PY / "models/minimax_m3"
    targets = [f"minimax_m3_nvfp4__sm_107__tp{tp}" for tp in (2, 4, 8)]
    targets.append("minimax_m3_nvfp4__sm_103__tp4")
    source.mkdir(parents=True)
    (source / "routing.py").write_text(
        "\n".join(
            f'@routes("Arch{i}")\ndef route_{i}(config):\n'
            f"    from .{name}.modeling import Model as Model{i}\n    return Model{i}\n"
            for i, name in enumerate(targets)
        )
    )
    prefix = "unittest/_torch/modeling_v2/models/minimax_m3"
    router_tests = {
        tp: f"{prefix}/minimax_m3_nvfp4__sm_107__tp{tp}/ops/moe/test_modeling_v2_m3_router_tc.py"
        for tp in (2, 4, 8)
    }
    engines = {
        name: f"{prefix}/{name}/ops/moe/test_modeling_v2_m3_moe_engine.py" for name in targets
    }
    rule.yaml_index.blocks[0].tests.remove(_UNIT)
    rule.yaml_index.blocks.append(
        Block(
            yaml_stem="l0_gr100",
            block_index=0,
            condition={"terms": {"stage": "post_merge"}},
            tests=[*router_tests.values(), *engines.values()],
        )
    )
    stages = {
        name: Stage(name, yaml, "x86_64", 1, 1, {"stage": stage})
        for name, yaml, stage in (
            ("CPU-Generic-x86-1", "l0_cpu", "pre_merge"),
            ("GR100-PyTorch-Post-Merge-1", "l0_gr100", "post_merge"),
            ("GR100-PyTorch-1", "l0_gr100", "pre_merge"),
        )
    }
    rule = ModelingV2Rule(rule.yaml_index, stages, tmp_path)

    result = _apply(rule, f"{_PY}/models/{family}/{target}/{relative}")

    expected = {_TREE, engines[target]} if family == "minimax_m3" else {_TREE, _GPT_OSS_ACCURACY}
    expected_stages = {"CPU-Generic-x86-1"}
    if family == "minimax_m3":
        expected_stages.add("GR100-PyTorch-Post-Merge-1")
    if router_tp is not None:
        expected.add(router_tests[router_tp])
    assert _selected(result) == expected
    assert result.affected_stages == expected_stages


@pytest.fixture(scope="module")
def repository_rule() -> tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]]:
    repo = Path(__file__).resolve().parents[4]
    index = YAMLIndex.load(repo / "tests/integration/test_lists/test-db")
    stages = parse_stages_from_groovy(repo / "jenkins/L0_Test.groovy", include_post_merge=True)
    return ModelingV2Rule(index, stages, repo_root=repo), index, stages


_SERVE = "tensorrt_llm/serve/openai_server.py"
_QSA = "tensorrt_llm/_torch/attention/backends/sparse/qsa/kernels.py"


def test_fallback_protects_consumers_and_rule_selections(repository_rule):
    rule, index, _ = repository_rule
    family = f"{_PY}/models/kimi_k3_vl/routing.py"
    selected = _apply(rule, family)
    assert selected and selected.scope == "modelingv2only"
    cpu_list = "tests/integration/test_lists/test-db/l0_cpu.yml"
    pr = PRInputs([_SERVE, _QSA, family, cpu_list], {})
    contributions = [selected, RuleResult({cpu_list}, set(), "testlistonly", "")]
    providers = rule.fallback_providers(pr, contributions)
    removed = rule.fallback_removals(providers, contributions)
    dropped = set().union(*removed.values())
    assert any("/minimax_m3/" in entry for entry in dropped)
    assert not dropped & _selected(selected)
    assert all(entry.startswith("unittest/_torch/modeling_v2/models/") for entry in dropped)
    for block in index.blocks:
        key = (block.yaml_stem, block.block_index)
        if key in removed:
            assert block.condition["terms"]["stage"] == "pre_merge"
            assert block.condition["ranges"]["system_gpu_count"]["lte"] == 1
            assert set(block.tests) - removed[key]
    for consumer in ("mistral_large4", "qwen4_exp", "nemotron_shortcut", "kimi_k3_vl"):
        assert not any(f"/{consumer}/" in entry for entry in dropped)


@pytest.mark.parametrize(
    "path",
    [
        "tensorrt_llm/llmapi/llm_args.py",
        "cpp/tensorrt_llm/kernels/example.cu",
        "tensorrt_llm/serve_extra/server.py",
        "tests/integration/test_lists/test-db/l0_b300.yml",
        "tests/integration/test_lists/waives.txt",
        "tests/integration/defs/test_unittests.py",
        "tests/unittest/conftest.py",
    ],
)
def test_fallback_rejects_unknown_and_shared_changes_even_if_claimed(path):
    claimed = RuleResult({path}, set(), "testsonly", "")
    assert not ModelingV2Rule.fallback_providers(PRInputs([_SERVE, path], {}), [claimed])


def test_forced_fallback_keeps_all_units():
    forced = RuleResult(set(), set(), None, "unsafe")
    assert not ModelingV2Rule.fallback_providers(PRInputs([_SERVE], {}), [forced])


def test_fallback_main_preserves_baseline_and_resizes_only_narrowed_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    units = "unittest/_torch/modeling_v2/models"
    source = tmp_path / _PY / "models/first"
    source.mkdir(parents=True)
    (source / "op.py").write_text("from tensorrt_llm.serve import protocol")
    root = tmp_path / "tests" / units
    for family in ("first", "second", "third"):
        (root / family).mkdir(parents=True)
        (root / family / "test_op.py").touch()
    (root / "second/test_op.py").write_text(
        "from tensorrt_llm._torch.modeling_v2.models.first import op"
    )
    stage = "DGX_B300-PyTorch-1"
    stages = {
        stage: Stage(stage, "l0_b300", "x86_64", 1, 4),
        "CPU-1": Stage("CPU-1", "l0_cpu", "x86_64", 1, 1),
    }
    monkeypatch.setattr(main_module, "parse_stages_from_groovy", lambda *a, **kw: stages)
    groovy = tmp_path / "test.groovy"
    groovy.touch()
    input_file = tmp_path / "input.json"
    input_file.write_text(json.dumps({"changed_files": [_SERVE]}))
    keep = ["unittest/stock", _TREE, _GPT_OSS_ACCURACY, f"{units}/first", f"{units}/second"]
    drop = f"{units}/third TIMEOUT (30)"
    condition = {
        "terms": {"stage": "pre_merge", "backend": "pytorch"},
        "ranges": {"system_gpu_count": {"lte": 1}},
    }
    blocks = [
        {"condition": condition, "tests": [*keep, drop]},
        {"condition": condition, "tests": [drop]},
    ]
    (tmp_path / "l0_b300.yml").write_text(json.dumps({"l0_b300": blocks}))
    args = main_module._Args(
        input_json=str(input_file),
        repo_root=str(tmp_path),
        test_db=str(tmp_path),
        groovy_file=str(groovy),
        list_needed_diffs=False,
        coverage_db=None,
        coverage_db_meta=None,
        no_data_policy="file",
    )

    def run():
        assert main_module._run(args) == 0
        return json.loads(capfd.readouterr().out)

    preflight = run()
    assert preflight["scope"] is None
    assert not (tmp_path / "cbts_mv2_test_db").exists()
    args.prune_modeling_v2 = True
    decision = run()
    assert decision["scope"] == "mv2_pruned"
    assert decision["sanity_required"] and decision["perfsanity_required"]
    assert set(decision["affected_stages"]) == set(stages)
    assert decision["affected_stage_test_counts"] == {stage: len(keep) + 1}
    assert decision["affected_stage_split_counts"] == {stage: 1}
    narrowed = YAMLIndex.load(tmp_path / decision["test_db_dir_override"])
    assert [block.tests for block in narrowed.blocks] == [keep, [drop]]

    (source.parent.parent / "shared.py").write_text("from tensorrt_llm import serve")
    assert run()["scope"] is None
    (source.parent.parent / "shared.py").write_text("invalid !")
    assert run()["scope"] is None


def test_k31_single_and_multi_gpu_registrations_are_complementary(repository_rule):
    _, index, _ = repository_rule
    prefix = "unittest/_torch/modeling_v2/models/kimi_k31/"
    masks = {}
    for block in index.blocks:
        if block.yaml_stem not in ("l0_b300", "l0_gb300", "l0_gb300_multi_gpus"):
            continue
        stage = block.condition["terms"]["stage"]
        for entry in block.tests:
            if not entry.startswith(prefix):
                continue
            args = shlex.split(entry)
            mask = args[args.index("-m") + 1] if "-m" in args else None
            masks.setdefault(args[0].removeprefix(prefix), []).append(
                (block.yaml_stem, stage, mask)
            )

    assert masks["kimi_k31_pro_mxfp4__sm_10x__default"] == [("l0_b300", "pre_merge", None)]
    for target in (
        "kimi_k31_pro_mxfp4__sm_103__tep",
        "kimi_k31_pro_mxfp4__sm_103__dep",
        "ops",
        "kernels",
    ):
        assert sorted(masks[target]) == [
            ("l0_b300", "pre_merge", "not gpu2 and not gpu4"),
            ("l0_gb300_multi_gpus", "post_merge", "gpu2 or gpu4"),
        ]


def _m3_companion_tests() -> tuple[set[str], set[str], set[str]]:
    root = "unittest/_torch/modeling_v2/models/minimax_m3"
    comm = {
        f"{root}/minimax_m3_nvfp4__sm_103__tp{tp}/ops/comm/test_modeling_v2_m3_{name}.py"
        for tp in (4, 8)
        for name in ("mc_allreduce_norm_op_matrix", "mc_finalize_allreduce_norm")
    }
    moe = {
        f"{root}/minimax_m3_nvfp4__sm_103__tp{tp}/ops/moe/test_modeling_v2_m3_{name}.py"
        for tp in (4, 8)
        for name in ("moe_engine", "router_gemv", "router_gemv_fp4", "router_tc")
    } | {f"{root}/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe16_engine.py"}
    fp4 = {
        f"{root}/minimax_m3_nvfp4__sm_107__tp4/{directory}/test_modeling_v2_m3_{name}.py"
        for directory, name in (
            ("ops/m3_moe", "moe_flat_gate_tp4"),
            ("ops/moe", "moe16_engine"),
            ("ops/moe", "moe_engine"),
        )
    }
    return comm, moe, fp4


def _test_stages(
    result: RuleResult, index: YAMLIndex, stages: dict[str, Stage], test_path: str
) -> set[str]:
    def covers_test(entry: str) -> bool:
        args = shlex.split(entry)
        target = args[0].split("::")[0]
        if test_path != target and not test_path.startswith(target.rstrip("/") + "/"):
            return False
        for arg in args:
            if arg.startswith("--ignore="):
                ignored = arg.removeprefix("--ignore=").removeprefix("tests/").rstrip("/")
                if test_path == ignored or test_path.startswith(ignored + "/"):
                    return False
            if arg.startswith("--ignore-glob=") and fnmatch.fnmatch(
                test_path, arg.removeprefix("--ignore-glob=").removeprefix("tests/")
            ):
                return False
        return True

    selected_blocks = {
        key
        for key, prefixes in result.block_filters.items()
        if any(covers_test(entry) for entries in prefixes.values() for entry in entries)
    }
    return {
        stage.name
        for block in index.blocks
        if (block.yaml_stem, block.block_index) in selected_blocks
        for stage in stages.values()
        if stage.yaml_stem == block.yaml_stem and block_matches_stage(block, stage)
    } & result.affected_stages


@pytest.mark.parametrize(
    "relative",
    [
        "comm/m3_allreduce.py",
        "moe/m3_router_gemv.py",
        "moe/m3_router_gemv_fp4.py",
        "moe/m3_router_tc.py",
    ],
)
def test_m3_family_sources_keep_companion_configurations(
    repository_rule: tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]], relative: str
) -> None:
    rule, index, stages = repository_rule
    result = _apply(rule, f"{_PY}/models/minimax_m3/ops/{relative}")
    comm, moe, fp4 = _m3_companion_tests()
    if relative == "comm/m3_allreduce.py":
        expected = {
            path: {f"GB300-4_GPUs-PyTorch-Post-Merge-{i}" for i in (1, 2, 3)} for path in comm
        }
    else:
        expected = {path: {"DGX_B300-PyTorch-1"} for path in moe}
        if relative == "moe/m3_router_gemv_fp4.py":
            expected.update({path: {"GR100-PyTorch-Post-Merge-1"} for path in fp4})
    for path, expected_stages in expected.items():
        assert expected_stages <= _test_stages(result, index, stages, path), path


def _m3_family_check_stages() -> dict[str, set[str]]:
    root = "unittest/_torch/modeling_v2/models/minimax_m3"
    # l0_cpu runs the launcher test on both CPU architectures and the others on x86_64 only.
    on_both = {"test_collective_launcher_cleanup.py"}

    def cpu_stages(relative: str) -> set[str]:
        archs = ("arm", "x86") if relative in on_both else ("x86",)
        return {f"CPU-Generic-{arch}-{split}" for arch in archs for split in (1, 2)}

    return {
        f"{root}/{relative}": cpu_stages(relative)
        | (
            {"GR100-PyTorch-Post-Merge-1"}
            if relative == "test_shared_kernel_contracts.py"
            else set()
        )
        for relative in (
            "test_collective_launcher_cleanup.py",
            "test_modeling_v2_eagle3_worker_api.py",
            "test_shared_kernel_contracts.py",
            "ops/spec/test_modeling_v2_spec_tail_contracts.py",
        )
    }


@pytest.mark.parametrize(
    "name",
    [
        "__init__",
        "state",
        "runtime",
        "reference",
        "phase_plan",
        "m3_router_gemv",
        "m3_router_gemv_fp4",
        "m3_router_tc",
    ],
)
def test_m3_family_sources_keep_family_root_checks(
    repository_rule: tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]], name: str
) -> None:
    rule, index, stages = repository_rule
    result = _apply(rule, f"{_PY}/models/minimax_m3/ops/moe/{name}.py")
    for path, expected_stages in _m3_family_check_stages().items():
        assert expected_stages <= _test_stages(result, index, stages, path), path


def _m3_allreduce_tests() -> set[str]:
    return {
        "unittest/_torch/modeling_v2/models/minimax_m3/"
        f"minimax_m3_nvfp4__sm_103__tp{tp}/comm/test_modeling_v2_m3_allreduce.py"
        for tp in (4, 8)
    }


@pytest.mark.parametrize(
    "relative",
    ["comm/mc_workspace.py", "comm/reference.py", "gemm/__init__.py", "gemm/prequant.py"],
)
def test_m3_family_sources_keep_unmoved_allreduce(
    repository_rule: tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]], relative: str
) -> None:
    rule, index, stages = repository_rule
    result = _apply(rule, f"{_PY}/models/minimax_m3/ops/{relative}")
    expected_stages = {f"GB300-4_GPUs-PyTorch-Post-Merge-{split}" for split in (1, 2, 3)}
    for path in _m3_allreduce_tests():
        assert expected_stages <= _test_stages(result, index, stages, path), path


@pytest.mark.parametrize(
    "relative",
    [
        f"gpt_oss/{_GPT_OSS_TARGET}/modeling.py",
        "minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py",
    ],
)
def test_other_sources_do_not_select_m3_companion_configurations(
    repository_rule: tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]], relative: str
) -> None:
    rule, index, stages = repository_rule
    result = _apply(rule, f"{_PY}/models/{relative}")
    for paths in (*_m3_companion_tests(), _m3_family_check_stages(), _m3_allreduce_tests()):
        for path in paths:
            assert not _test_stages(result, index, stages, path), path


@pytest.mark.parametrize("relative", ["csrc/kernel.cu", "fake_ops.py", "routing.py"])
def test_k3_uses_modeling_v2_selection(rule, relative):
    path = f"{_PY}/models/kimi_k3_vl/{relative}"
    assert _is_mv2_claim(path)
    assert _apply(rule, path).scope == "modelingv2only"


@pytest.mark.parametrize("relative", ["csrc/k3MnnvlAllreduce.cu", "routing.py"])
def test_k3_family_paths_select_kernel_collective_and_host_tests(rule, relative):
    prefix = "unittest/_torch/modeling_v2/models/kimi_k3_vl"
    kernel_tests = {
        f"{prefix}/ops/comm/test_k3_mnnvl_comm.py",
        f"{prefix}/kernels/k3_sandwich/test_k3_sandwich.py",
    }
    matrix = f"{prefix}/ops/comm/test_modeling_v2_mnnvl_allgather_split_op_matrix.py"
    norm = f"{prefix}/ops/norm/test_modeling_v2_attn_res_rmsnorm_fwd.py"
    native = f"{prefix}/test_modeling_v2_k3_native.py"
    host = f"{prefix}/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_tp16_moetp4ep4_decode_step.py"
    accuracy = "accuracy/modeling_v2/kimi_k3_vl/target/test_accuracy.py::TestKimiK3::test_gsm8k"
    # The broad single-GPU entry excludes the family directory; its
    # single-GPU tests and collective tests have separate stage entries.
    rule.yaml_index.blocks[0].tests.remove(_UNIT)
    rule.yaml_index.blocks[0].tests.extend([f"{_UNIT} --ignore={prefix}", native, accuracy])
    rule.yaml_index.blocks[1].tests.extend([*sorted(kernel_tests), matrix])
    rule.yaml_index.blocks[2].tests.append(norm)
    rule.yaml_index.blocks[3].tests.append(host)
    result = _apply(rule, f"{_PY}/models/kimi_k3_vl/{relative}")
    selected = kernel_tests | {matrix, norm, native, host, accuracy, _TREE}
    assert _selected(result) == selected
    assert result.affected_stages == {
        "DGX_B300-PyTorch-1",
        "B200-PyTorch-1",
        "GB300-4_GPUs-PyTorch-1",
        "CPU-Generic-x86-1",
    }
    assert result.scope == "modelingv2only"
    other = _selected(_apply(rule, f"{_PY}/models/gpt_oss/csrc/kernel.cu"))
    assert not (selected - {_TREE}) & other


def test_k3_ci_runs_once_on_b300_or_gb300_by_topology():
    repo = Path(__file__).resolve().parents[4]
    prefix = "unittest/_torch/modeling_v2/models/kimi_k3_vl/"
    root = repo / "tests" / prefix

    def files(name: str) -> set:
        """The test files a list entry runs: the file, or every test file under the directory."""
        if (root / name).is_dir():
            return {p.relative_to(root).as_posix() for p in (root / name).rglob("test_*.py")}
        return {name}

    index = YAMLIndex.load(repo / "tests/integration/test_lists/test-db")
    listed = {}
    for block in index.blocks:
        for entry in block.tests:
            target = entry.split()[0].split("::")[0]
            if target.startswith(prefix):
                listed.setdefault(block.yaml_stem, set()).update(files(target.removeprefix(prefix)))
    gr100 = listed.get("l0_gr100", set())
    other_gpu = set().union(
        *(v for stem, v in listed.items() if stem not in ("l0_gr100", "l0_cpu"))
    )
    # The unit tests mirror the family's source tree (and its targets), so they sit in subdirectories.
    # Tests whose GPU stage is the single-GPU GR100 stage (SM107) are not part of this check; their
    # cpu_only cases may also run in l0_cpu.
    expected = files("") - (gr100 - other_gpu)
    # The 4-GPU MNNVL tests, by path under the family's unit directory: they run on GB300. Every other GPU test runs on
    # B300, except the two sets below.
    collective_tests = {
        "kernels/k3_fused_moe/test_k3_fused_moe_push.py",
        "kernels/k3_fused_moe/test_k3_latent_reduce.py",
        "kernels/k3_fused_moe/test_k3_moe_front.py",
        "kernels/k3_sandwich/test_k3_sandwich.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/kernels/k3_moe_engines/test_k3_moe_push.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/test_modeling_v2_kimi_k3_decode_comm_tp16_moetp16ep1_op_matrix.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/test_modeling_v2_kimi_k3_decode_moe_tp16_moetp16ep1_op_matrix.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/kernels/k3_markov/test_k3_markov.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/kernels/k3_spec_accept/test_k3_spec_accept_sharded.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_k3_markov_op_matrix.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_k3_sandwich_plain_op_matrix.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_k3_spec_accept_op_matrix.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py",
        "ops/comm/test_k3_mnnvl_comm.py",
        "ops/comm/test_modeling_v2_k3_allreduce_op_matrix.py",
        "ops/comm/test_modeling_v2_k3_latent_reduce_op_matrix.py",
        "ops/comm/test_modeling_v2_k3_sandwich_oproj_op_matrix.py",
        "ops/comm/test_modeling_v2_k3_sandwich_tail_op_matrix.py",
        "ops/comm/test_modeling_v2_mnnvl_allgather_split_op_matrix.py",
        "ops/comm/test_modeling_v2_mnnvl_allreduce_attn_res_op_matrix.py",
        "ops/comm/test_modeling_v2_mnnvl_fusion_allreduce_op_matrix.py",
        "ops/moe/test_modeling_v2_k3_moe_front_op_matrix.py",
        "test_modeling_v2_mnnvl_mcast_workspace_op_matrix.py",
        "kimi_k3_nvfp4__sm_107__dep16/test_k3_megamoe.py",
        "ops/comm/test_core_allreduce.py",
        "ops/comm/test_k3_lamport_ar_ull.py",
        "ops/gemm/test_k3_fp8w_gemm_push_cells.py",
        *files("kernels/k3r_comm"),
    }
    assert collective_tests <= expected, collective_tests - expected
    # The tests that run on the MXFP4 targets' SM (sm_100; B300 is sm_103): one B200. Their kernels are certified on
    # sm_100 only, except the parity test of the family's attention-residual CUDA against the built-in ops.
    sm100_tests = {
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_k3_dspark_mla_ops.py",
        "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py",
        "ops/attention/test_modeling_v2_k3_cute_dsl_mla_decode.py",
        "ops/attention/test_modeling_v2_k3_flashinfer_mla_decode.py",
        "ops/attention/test_modeling_v2_k3_load_chunked_kv_cache_for_mla.py",
        "ops/attention/test_modeling_v2_k3_merge_chunked_attention_for_mla.py",
        "ops/norm/test_attn_res_v1_parity.py",
        "test_kimi_k3_mla_steps.py",
    }
    # The all-reduce off MNNVL: four x86 B200 (GB300 has MNNVL).
    non_mnnvl_tests = {
        "ops/comm/test_modeling_v2_k3_allreduce_fallback_op_matrix.py",
    }
    assert sm100_tests | non_mnnvl_tests <= expected, (sm100_tests | non_mnnvl_tests) - expected
    stages = parse_stages_from_groovy(repo / "jenkins/L0_Test.groovy")
    seen = set()
    for block in index.blocks:
        for entry in block.tests:
            target = entry.split()[0].split("::")[0]
            if not target.startswith(prefix):
                # Broad directory entries must exclude this family outside its
                # dedicated stages, or the GPU coverage would be duplicated.
                if prefix.startswith(target.rstrip("/") + "/"):
                    assert any(
                        prefix.rstrip("/") == arg.removeprefix("--ignore=").rstrip("/")
                        for arg in entry.split()
                        if arg.startswith("--ignore=")
                    ), (block.yaml_stem, entry)
                continue
            if block.yaml_stem == "l0_gr100":
                continue
            for name in sorted(files(target.removeprefix(prefix))):
                if block.yaml_stem == "l0_cpu" and name in gr100:
                    continue
                assert name not in seen, (block.yaml_stem, name)
                seen.add(name)
                if block.yaml_stem == "l0_cpu":
                    assert name not in collective_tests | sm100_tests | non_mnnvl_tests, (
                        block.yaml_stem,
                        name,
                    )
                    continue
                multi = name in collective_tests
                post_merge = multi and block.yaml_stem == "l0_gb300_multi_gpus"
                if name in sm100_tests:
                    yaml_stem, count = "l0_b200", 1
                elif name in non_mnnvl_tests:
                    yaml_stem, count = "l0_dgx_b200", 4
                elif multi:
                    yaml_stem, count = "l0_gb300", 4
                else:
                    yaml_stem, count = "l0_b300", 1
                assert post_merge or block.yaml_stem == yaml_stem, name
                assert block.condition["ranges"]["system_gpu_count"] == {"gte": count, "lte": count}
                assert block.condition["terms"]["stage"] == (
                    "post_merge" if post_merge else "pre_merge"
                )
                # The parsed stages are the pre-merge L0 stages.
                assert post_merge or any(
                    stage.yaml_stem == block.yaml_stem and block_matches_stage(block, stage)
                    for stage in stages.values()
                ), (block.yaml_stem, name)
    assert seen == expected


def test_stage_coverage_requires_an_affected_stage(
    repository_rule: tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]],
) -> None:
    rule, index, stages = repository_rule
    source = f"{_PY}/models/minimax_m3/ops/comm/m3_allreduce.py"
    result = _apply(rule, source)
    paths, _, _ = _m3_companion_tests()
    path = sorted(paths)[0]
    assert _test_stages(result, index, stages, path)
    result.affected_stages.clear()
    assert not _test_stages(result, index, stages, path)


def test_weight_layout_selects_mirror_tests_and_importers(
    rule: ModelingV2Rule, tmp_path: Path
) -> None:
    wl_root_test = "unittest/_torch/modeling_v2/weight_layout/test_weight_transform.py"
    wl_moe_parity = "unittest/_torch/modeling_v2/weight_layout/moe/test_moe_weight_pack_parity.py"
    wl_gemm_test = "unittest/_torch/modeling_v2/weight_layout/gemm/test_gemm_weight_layout.py"
    external_importer = "unittest/_torch/modeling_v2/moe/test_catalog_uses_layout.py"

    rule.yaml_index.blocks[0].tests.remove(_UNIT)
    rule.yaml_index.blocks[2].tests.extend([wl_moe_parity, wl_gemm_test])
    rule.yaml_index.blocks[3].tests.extend([wl_root_test, external_importer])

    wl_src = tmp_path / _PY / "weight_layout"
    (wl_src / "moe").mkdir(parents=True)
    (wl_src / "gemm").mkdir(parents=True)
    (wl_src / "__init__.py").touch()
    (wl_src / "transform.py").write_text("class WeightTransform:\n    pass\n")
    (wl_src / "moe/__init__.py").touch()
    (wl_src / "moe/cutlass.py").write_text("from ..transform import WeightTransform\n")
    (wl_src / "gemm/__init__.py").touch()
    (wl_src / "gemm/linear.py").write_text("from ..transform import WeightTransform\n")

    catalog_moe = tmp_path / _PY / "catalog/moe"
    catalog_moe.mkdir(parents=True)
    (catalog_moe / "op.py").write_text(
        "from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutlass import WeightTransform\n"
    )
    (tmp_path / _PY / "models/gpt_oss" / _GPT_OSS_TARGET / "modeling.py").write_text(
        "from ....catalog.moe.op import WeightTransform\n\nclass Model:\n    pass\n"
    )

    for rel_test in (wl_root_test, wl_moe_parity, wl_gemm_test):
        path = tmp_path / "tests" / rel_test
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_ok():\n    pass\n")
    ext_path = tmp_path / "tests" / external_importer
    ext_path.parent.mkdir(parents=True, exist_ok=True)
    ext_path.write_text(
        "from tensorrt_llm._torch.modeling_v2.weight_layout.moe import cutlass\n\n"
        "def test_importer():\n    assert cutlass is not None\n"
    )

    moe_result = _apply(rule, f"{_PY}/weight_layout/moe/cutlass.py")
    assert moe_result is not None
    assert moe_result.scope == "modelingv2only" and moe_result.sanity_relevant is False
    assert _selected(moe_result) == {wl_moe_parity, external_importer, _GPT_OSS_ACCURACY, _TREE}
    assert moe_result.affected_stages == {
        "B200-PyTorch-1",
        "CPU-Generic-x86-1",
        "DGX_B300-PyTorch-1",
    }

    root_result = _apply(rule, f"{_PY}/weight_layout/transform.py")
    assert root_result is not None
    assert _selected(root_result) == {
        wl_root_test,
        wl_moe_parity,
        wl_gemm_test,
        external_importer,
        _GPT_OSS_ACCURACY,
        _TREE,
    }
    assert "GB300-4_GPUs-PyTorch-1" not in root_result.affected_stages

    for fallback_path in (
        f"{_PY}/weight_layout/attention/mla.py",
        f"{_PY}/weight_layout/moe/fixture.bin",
    ):
        fallback_result = _apply(rule, fallback_path)
        assert fallback_result is not None
        assert {_DEEPSEEK_ACCURACY, _COMM, _NATIVE_UNIT} <= _selected(fallback_result)


@pytest.mark.parametrize(
    ("relative", "expected_unit_prefix"),
    [
        ("weight_layout/transform.py", "unittest/_torch/modeling_v2/weight_layout"),
        ("weight_layout/moe/cutlass.py", "unittest/_torch/modeling_v2/weight_layout/moe"),
    ],
)
def test_repository_weight_layout_is_scoped_by_importers(
    repository_rule: tuple[ModelingV2Rule, YAMLIndex, dict[str, Stage]],
    relative: str,
    expected_unit_prefix: str,
) -> None:
    from pathlib import PurePosixPath

    rule, index, stages = repository_rule
    prefixes = rule._prefixes_for(f"{_PY}/{relative}")
    assert prefixes is not None
    importers = rule._importers(PurePosixPath(relative))
    assert importers is not None
    importing_targets, _ = importers

    result = _apply(rule, f"{_PY}/{relative}")
    assert result is not None and result.scope == "modelingv2only"
    assert _test_stages(
        result,
        index,
        stages,
        "unittest/_torch/modeling_v2/weight_layout/moe/test_moe_weight_pack_parity.py",
    )
    if expected_unit_prefix.endswith("/weight_layout"):
        assert _test_stages(
            result,
            index,
            stages,
            "unittest/_torch/modeling_v2/weight_layout/test_weight_transform.py",
        )
    selected_accuracy = {
        entry for entry in _selected(result) if entry.startswith("accuracy/modeling_v2/")
    }
    if not importing_targets:
        assert not selected_accuracy
