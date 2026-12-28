# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for verified formatting and VisualGen schema selection."""

from __future__ import annotations

import difflib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage, YAMLIndex, parse_stages
from cbts.command.main import Selector, _load_pr_inputs, main
from cbts.coverage.tier import coverage_preflight
from cbts.rules.base import PRInputs
from cbts.rules.python_formatting import PythonFormattingRule, is_formatting_only_change
from cbts.rules.tests_def import TestsDefRule as CbtsTestsDefRule
from cbts.rules.visual_gen import VisualGenRule, _is_vg_claim

pytestmark = pytest.mark.cpu_only
REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA = "tensorrt_llm/schemas/trtllm-serve-visual-gen-config.schema.json"
SCHEMA_TEST = "unittest/llmapi/test_trtllm_serve_config_schemas.py"


def _diff(before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True)))


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("def f():\n    return (1, )\n", "def f():\n    return (1,)\n", True),
        (
            "def f(x):\n    return isinstance(\n        x,\n        int) and x\n",
            "def f(x):\n    return isinstance(x, int) and x\n",
            True,
        ),
        ("value = (\n    1 + 2\n)\n", "value = 1 + 2\n", True),
        ("value = 'a'\n", 'value = "a"\n', True),
        ("value = 1\n", "value = 2\n", False),
        ("def f():\n    return 1\n", "def f():\n    return 2\n", False),
        ("def f():\n    'old'\n    pass\n", "def f():\n    'new'\n    pass\n", False),
        ("value = 1 # noqa: F841\n", "value = 1 # noqa: E501\n", False),
        ("# coding: utf-8\nvalue = 1\n", "# coding: latin-1\nvalue = 1\n", False),
        ("value = 1 # type: int\n", "value = 1 # type: str\n", False),
        ("", "value = 1\n", False),
        ("value = 1\n", "", False),
        ("def f(:\n", "def f( :\n", False),
        ("value = '''a\nb'''\n", "value = '''a\n b'''\n", False),
    ],
)
def test_formatting_requires_equal_complete_syntax_and_comments(
    before: str, after: str, expected: bool
) -> None:
    assert is_formatting_only_change(after, _diff(before, after)) is expected


@pytest.mark.parametrize("patch", ["", "@@ -1,1 +1,1 @@\n-value=1\n+value= 2\n"])
def test_missing_or_mismatched_patch_is_not_formatting(patch: str) -> None:
    assert not is_formatting_only_change("value = 1\n", patch)


@pytest.mark.parametrize("prefix", ["rename from old.py\n", "old mode 100644\n"])
def test_path_and_mode_changes_are_not_formatting(prefix: str) -> None:
    assert not is_formatting_only_change("value = 1\n", prefix + _diff("value=1\n", "value = 1\n"))


def _formatting_pr(tmp_path: Path, path: str = "tensorrt_llm/example.py") -> PRInputs:
    before, after = "def f():\n    return (1, )\n", "def f():\n    return (1,)\n"
    source = tmp_path / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(after)
    input_path = tmp_path / "input.json"
    input_path.write_text(
        json.dumps({"changed_files": [path], "diffs": {path: _diff(before, after)}})
    )
    return _load_pr_inputs(input_path, tmp_path)


@pytest.mark.parametrize(
    "path",
    ["tensorrt_llm/example.py", "tensorrt_llm/visual_gen/args.py", "tests/unittest/example.py"],
)
def test_formatting_bypasses_source_rules_without_adding_cpu_tests(
    tmp_path: Path, path: str
) -> None:
    pr = _formatting_pr(tmp_path, path)
    assert pr.formatting_only_files == {path}
    result = CliRunner().invoke(
        main,
        [
            str(tmp_path / "input.json"),
            "--repo-root",
            str(tmp_path),
            "--test-db",
            str(REPO_ROOT / "tests/integration/test_lists/test-db"),
            "--stage-config-file",
            str(REPO_ROOT / "jenkins/scripts/test_stage_configs.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    decision = json.loads(result.stdout)
    assert decision["scope"] == "noop"
    assert decision["affected_stages"] == []
    assert not decision["sanity_required"]
    assert not decision["perfsanity_required"]


def test_formatting_does_not_hide_an_unhandled_code_change(tmp_path: Path) -> None:
    pr = _formatting_pr(tmp_path)
    pr.changed_files.append("cpp/changed.cpp")
    result = Selector({}).run(pr, [PythonFormattingRule()])
    assert result.scope is None
    assert result.reasons[-1]["files"] == ["cpp/changed.cpp"]


def test_formatting_does_not_hide_a_renamed_files_old_path(tmp_path: Path) -> None:
    pr = _formatting_pr(tmp_path)
    pr.changed_files.append("tensorrt_llm/old.py")
    result = Selector({}).run(pr, [PythonFormattingRule()])
    assert result.scope is None
    assert result.reasons[-1]["files"] == ["tensorrt_llm/old.py"]


def test_rename_from_noop_path_is_not_classified_as_formatting(tmp_path: Path) -> None:
    _formatting_pr(tmp_path)
    input_path = tmp_path / "input.json"
    data = json.loads(input_path.read_text())
    old_path = "tests/microbenchmarks/old.py"
    data["changed_files"].append(old_path)
    data["diffs"][old_path] = data["diffs"]["tensorrt_llm/example.py"]
    input_path.write_text(json.dumps(data))
    pr = _load_pr_inputs(input_path, tmp_path)
    assert not pr.formatting_only_files


def _vg_rule(*, schema_tests: bool = True, cpu_stage: bool = True) -> VisualGenRule:
    index = YAMLIndex()
    index.blocks = [
        Block("l0_b200", 0, {}, ["unittest/_torch/visual_gen/test_wan.py"]),
        Block("l0_cpu", 0, {}, [SCHEMA_TEST] if schema_tests else ["unittest/tools"]),
    ]
    stages = {"B200-PyTorch-1": Stage("B200-PyTorch-1", "l0_b200", "x86_64", 1, 1)}
    if cpu_stage:
        stages["CPU-Generic-x86-1"] = Stage("CPU-Generic-x86-1", "l0_cpu", "x86_64", 1, 1)
    return VisualGenRule(index, stages)


def test_schema_claim_is_exact_and_retains_validation() -> None:
    assert _is_vg_claim(SCHEMA)
    assert not _is_vg_claim(SCHEMA + ".bak")
    assert not _is_vg_claim("tensorrt_llm/schemas/trtllm-serve-config.schema.json")
    result = _vg_rule().apply(PRInputs([SCHEMA], {}))
    assert result is not None and result.scope == "visualgenonly"
    assert result.affected_stages == {"B200-PyTorch-1", "CPU-Generic-x86-1"}
    assert result.block_filters[("l0_cpu", 0)] == {SCHEMA_TEST: {SCHEMA_TEST}}


@pytest.mark.parametrize(("schema_tests", "cpu_stage"), [(False, True), (True, False)])
def test_schema_requires_runnable_validation(schema_tests: bool, cpu_stage: bool) -> None:
    result = _vg_rule(schema_tests=schema_tests, cpu_stage=cpu_stage).apply(PRInputs([SCHEMA], {}))
    assert result is not None and result.scope is None


@pytest.mark.parametrize("suffix", [" -k unrelated", " --ignore=anything", " SKIP (bug)"])
def test_schema_requires_unfiltered_validation(suffix: str) -> None:
    rule = _vg_rule()
    rule.yaml_index.blocks[1].tests[:] = [SCHEMA_TEST + suffix]
    result = rule.apply(PRInputs([SCHEMA], {}))
    assert result is not None and result.scope is None
    assert "schema validation stages unavailable" in result.reason


def test_public_api_falls_back_without_shared_validation() -> None:
    result = _vg_rule().apply(PRInputs([SCHEMA, "tensorrt_llm/visual_gen/args.py"], {}))
    assert result is not None and result.scope is None


def test_internal_visualgen_selection_is_unchanged() -> None:
    result = _vg_rule().apply(PRInputs(["tensorrt_llm/_torch/visual_gen/pipeline.py"], {}))
    assert result is not None and result.scope == "visualgenonly"
    assert result.affected_stages == {"B200-PyTorch-1"}


def _public_vg_rule() -> VisualGenRule:
    rule = _vg_rule()
    rule.yaml_index.blocks[1].tests.extend(
        [
            "unittest/api_stability",
            "unittest/llmapi/apps/test_serve_lazy_import.py",
            "unittest/others",
            "unittest/tools",
        ]
    )
    rule.yaml_index.blocks.append(
        Block(
            "l0_a10",
            0,
            {},
            [
                "test_e2e.py::test_trtllm_serve_example[pytorch] TIMEOUT (90)",
                "test_e2e.py::test_openai_chat_example[pytorch]",
                "test_e2e.py::test_openai_completions_example[pytorch]",
                "examples/serve/test_serve.py::test_config_override_precedence",
                "disaggregated/test_disaggregated.py::test_disaggregated_single_gpu",
                "llmapi/test_llm_examples.py::test_llmapi_server_example",
                "unittest/disaggregated/test_openai_server_info.py",
                "accuracy/test_llama.py",
            ],
        )
    )
    rule._stages_by_yaml["l0_a10"] = [
        ("A10-PyTorch-1", Stage("A10-PyTorch-1", "l0_a10", "x86_64", 1, 1))
    ]
    return rule


@pytest.mark.parametrize(
    "path",
    [
        "tensorrt_llm/visual_gen/args.py",
        "tensorrt_llm/visual_gen/sparse_attention.py",
        "tensorrt_llm/visual_gen/__init__.py",
        "tensorrt_llm/visual_gen/params.py",
        "tensorrt_llm/media/encoding.py",
    ],
)
def test_public_api_keeps_cpu_serving_and_sanity(path: str) -> None:
    rule = _public_vg_rule()
    result = rule.apply(PRInputs([path, SCHEMA], {}))
    assert result is not None and result.scope == "visualgenonly"
    assert result.affected_stages == {"B200-PyTorch-1", "CPU-Generic-x86-1", "A10-PyTorch-1"}
    assert result.sanity_relevant and result.perfsanity_relevant
    kept = {
        entry
        for prefixes in result.block_filters.values()
        for entries in prefixes.values()
        for entry in entries
    }
    assert set(rule.yaml_index.blocks[1].tests) <= kept
    assert set(rule.yaml_index.blocks[2].tests[:-1]) <= kept
    assert "accuracy/test_llama.py" not in kept


@pytest.mark.parametrize(
    "missing",
    [
        SCHEMA_TEST,
        "unittest/api_stability",
        "unittest/llmapi/apps/test_serve_lazy_import.py",
        "unittest/others",
        "test_e2e.py::test_openai_chat_example[pytorch]",
        "test_e2e.py::test_openai_completions_example[pytorch]",
        "examples/serve/test_serve.py::test_config_override_precedence",
    ],
)
def test_public_api_requires_every_shared_check(missing: str) -> None:
    rule = _public_vg_rule()
    for block in rule.yaml_index.blocks:
        block.tests[:] = [entry for entry in block.tests if entry != missing]
    result = rule.apply(PRInputs(["tensorrt_llm/visual_gen/args.py"], {}))
    assert result is not None and result.scope is None
    assert "required shared validation unavailable" in result.reason


@pytest.mark.parametrize("stem", ["l0_cpu", "l0_a10"])
def test_public_api_requires_runnable_validation_stages(stem: str) -> None:
    rule = _public_vg_rule()
    rule._stages_by_yaml.pop(stem)
    result = rule.apply(PRInputs(["tensorrt_llm/visual_gen/args.py"], {}))
    assert result is not None and result.scope is None


@pytest.mark.parametrize("suffix", [" -k unrelated", " --ignore=anything", " SKIP (bug)"])
def test_filtered_validation_does_not_satisfy_public_api_guard(suffix: str) -> None:
    rule = _public_vg_rule()
    block = rule.yaml_index.blocks[1]
    block.tests[:] = [entry + suffix if entry == SCHEMA_TEST else entry for entry in block.tests]
    result = rule.apply(PRInputs(["tensorrt_llm/visual_gen/args.py"], {}))
    assert result is not None and result.scope is None


def test_public_api_does_not_claim_unrelated_core_changes() -> None:
    rule = _public_vg_rule()
    result = Selector({}).run(
        PRInputs(["tensorrt_llm/visual_gen/args.py", "tensorrt_llm/llmapi/llm_args.py"], {}),
        [rule],
    )
    assert result.scope is None
    assert result.reasons[-1]["files"] == ["tensorrt_llm/llmapi/llm_args.py"]


@pytest.mark.parametrize(
    "name", ["A10-PyTorch-Post-Merge-1", "A10-OnDemand-PyTorch-1", "A10-2_GPUs-PyTorch-1"]
)
def test_public_api_accepts_validation_in_any_candidate_stage(name: str) -> None:
    rule = _public_vg_rule()
    rule._stages_by_yaml["l0_a10"] = [(name, Stage(name, "l0_a10", "x86_64", 1, 1))]
    result = rule.apply(PRInputs(["tensorrt_llm/visual_gen/args.py"], {}))
    assert result is not None and result.scope == "visualgenonly"
    assert name in result.affected_stages


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (
            "tensorrt_llm/_torch/modeling_v2/catalog/_op.py",
            {"h3_pipeline", "fasth3", "ops", "second_consumer", "second_other"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/models/wan/ops/attention.py",
            {
                "h3_pipeline",
                "fasth3",
                "ops",
                "legacy",
                "catalog",
                "unused",
                "second_consumer",
                "second_other",
            },
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/__init__.py",
            {
                "h3_pipeline",
                "fasth3",
                "ops",
                "catalog",
                "unused",
                "second_consumer",
                "second_other",
            },
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/attention/_native.py",
            {"fasth3", "ops", "catalog", "contracts", "second_consumer"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/attention/unused.py",
            {"unused", "contracts"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/attention/csrc/attention.cu",
            {"fasth3", "ops", "catalog", "unused", "contracts", "second_consumer"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/csrc/shared.cpp",
            {"h3_pipeline", "fasth3", "ops"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/fasth3/csrc/fast.cu",
            {"fasth3"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/models/second/consumer/pipeline.py",
            {"second_consumer"},
        ),
        ("tensorrt_llm/_torch/modeling_v2/catalog/attention/core.py", {"fasth3", "ops"}),
        (
            "tensorrt_llm/_torch/modeling_v2/catalog/gemm/cublas_mm.py",
            {"h3_pipeline", "fasth3"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/vsa.py",
            {"fasth3", "ops", "contracts"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py",
            {"h3_pipeline"},
        ),
        (
            "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline_registry.py",
            {"h3_pipeline", "fasth3", "ops"},
        ),
    ],
)
def test_visualgen_v2_selects_consumers(tmp_path, changed, expected):
    family = "minimax_h3"
    unit = f"unittest/_torch/visual_gen/modeling_v2/models/{family}"
    quality = f"visual_gen/modeling_v2/{family}"
    files = {
        f"tensorrt_llm/_torch/visual_gen/modeling_v2/models/{family}/pipeline_registry.py": (
            "from .h3_pipeline.pipeline import Default\nfrom .fasth3.pipeline import Fast\n"
            "def route(config):\n    if config.fast:\n        return Fast\n    return Default\n"
        ),
        f"tensorrt_llm/_torch/visual_gen/modeling_v2/models/{family}/h3_pipeline/pipeline.py": (
            "from ..components.linear import project\nclass Default: pass"
        ),
        f"tensorrt_llm/_torch/visual_gen/modeling_v2/models/{family}/fasth3/pipeline.py": (
            "from ..ops.vsa import sparse\nfrom ..components.linear import project\nclass Fast: pass\n"
        ),
        f"tensorrt_llm/_torch/visual_gen/modeling_v2/models/{family}/components/linear.py": (
            "from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm as project"
        ),
        f"tensorrt_llm/_torch/visual_gen/modeling_v2/models/{family}/ops/vsa.py": (
            "from tensorrt_llm._torch.modeling_v2.catalog.attention.adapter import sparse\n"
            "from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sparse import launch"
        ),
        "tensorrt_llm/_torch/visual_gen/modeling_v2/models/second/pipeline_registry.py": (
            "from .consumer.pipeline import Consumer\nfrom .other.pipeline import Other\n"
            "def route(config):\n    if config.fast:\n        return Consumer\n    return Other\n"
        ),
        "tensorrt_llm/_torch/visual_gen/modeling_v2/models/second/consumer/pipeline.py": (
            "from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sparse import launch\n"
            "class Consumer: pass"
        ),
        "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/attention/sparse.py": "from ._native import launch",
        "tests/unittest/_torch/visual_gen/modeling_v2/catalog/attention/test_sparse.py": (
            "from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sparse import launch"
        ),
        "tensorrt_llm/_torch/modeling_v2/catalog/attention/adapter.py": "from .core import sparse",
        f"tests/{unit}/ops/test_vsa.py": (
            "from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vsa import sparse"
        ),
    }
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    entries = {
        "h3_pipeline": {
            f"{unit}/h3_pipeline/test_model.py",
            f"{quality}/h3_pipeline/test_quality.py",
        },
        "fasth3": {f"{unit}/fasth3/test_pipeline.py", f"{quality}/fasth3/test_quality.py"},
        "ops": {f"{unit}/ops/test_vsa.py"},
        "legacy": {
            "visual_gen/test_unrelated.py",
            "examples/visual_gen/test_visual_gen_multi_gpu.py",
            "unittest/_torch/visual_gen/models/minimax_h3/test_minimax_h3_pipeline.py",
        },
        "catalog": {"unittest/_torch/visual_gen/modeling_v2/catalog/attention/test_sparse.py"},
        "unused": {"unittest/_torch/visual_gen/modeling_v2/catalog/attention/test_unused.py"},
        "second_consumer": {"visual_gen/modeling_v2/second/consumer/test_quality.py"},
        "second_other": {"visual_gen/modeling_v2/second/other/test_quality.py"},
        "contracts": {"unittest/_torch/modeling_v2/test_modeling_v2_contracts.py"},
    }
    index = YAMLIndex()
    index.blocks = [
        Block(
            "l0_b200",
            0,
            {},
            sorted(set.union(*(paths for key, paths in entries.items() if key != "contracts"))),
        ),
        Block("l0_cpu", 0, {}, sorted(entries["contracts"])),
    ]
    stages = {"CPU-Generic-x86-1": Stage("CPU-Generic-x86-1", "l0_cpu", "x86_64", 1, 1)}
    rule = VisualGenRule(index, stages, tmp_path)
    result = rule.apply(PRInputs([changed], {}))
    assert result is not None
    selected = {
        e for block in result.block_filters.values() for tests in block.values() for e in tests
    }
    assert selected == set.union(*(entries[key] for key in expected))


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (
            "minimax_h3_quality_cases.py",
            {
                "h3_pipeline/test_loading.py",
                "h3_pipeline/test_parallel_quality.py",
                "h3_pipeline/test_quality.py",
            },
        ),
        ("fasth3/quality_case.py", {"fasth3/test_smoke.py"}),
    ],
)
def test_h3_v2_quality_changes_select_only_importing_l0_tests(changed, expected):
    index = YAMLIndex.load(REPO_ROOT / "tests/integration/test_lists/test-db")
    rule = CbtsTestsDefRule(index, {}, REPO_ROOT)
    family = "visual_gen/modeling_v2/minimax_h3"
    result = rule.apply(PRInputs([f"tests/integration/defs/{family}/{changed}"], {}))
    assert result is not None and result.scope == "testdefonly"
    selected = {path for filters in result.block_filters.values() for path in filters}
    assert selected == {f"{family}/{path}" for path in expected}


def _visualgen_selection(changed):
    index = YAMLIndex.load(REPO_ROOT / "tests/integration/test_lists/test-db")
    stages = parse_stages(
        REPO_ROOT / "jenkins/scripts/test_stage_configs.json", include_post_merge=True
    )
    rule = VisualGenRule(index, stages, REPO_ROOT)
    result = rule.apply(PRInputs([changed], {}))
    assert result is not None and result.scope == "visualgenonly"
    return {path for filters in result.block_filters.values() for path in filters}


@pytest.mark.parametrize(
    "module",
    [
        "catalog/attention/block_sparse_attention",
        "catalog/attention/cute_fmha",
        "catalog/attention/flash_attention_4",
        "catalog/attention/flashinfer_prefill",
        "catalog/attention/prims_dense_attention",
        "catalog/attention/prims_routed_attention",
        "catalog/attention/sol_predictor",
        "catalog/attention/trtllm_context_attention",
        "catalog/gemm/gate_up_swiglu_quack",
        "catalog/quantization/fp8_weight_quantize",
        "catalog/quantization/nvfp4_weight_quantize",
        "models/minimax_h3/ops/ulysses_qkv",
    ],
)
def test_visualgen_ops_select_only_importing_families(module):
    scope, op = module.rsplit("/", 1)
    selected = _visualgen_selection(f"tensorrt_llm/_torch/visual_gen/modeling_v2/{module}.py")
    unit = "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3"
    mirror = f"unittest/_torch/visual_gen/modeling_v2/{scope}/test_{op}.py"
    contracts = "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py"
    assert {
        mirror,
        contracts,
        f"{unit}/test_dependencies.py",
        f"{unit}/h3_pipeline/test_minimax_h3_pipeline.py",
        f"{unit}/fasth3/test_fasth3_pipeline.py",
    } <= selected
    catalog_consumers = {mirror}
    if op in {"prims_routed_attention", "sol_predictor"}:
        catalog_consumers.add(
            "unittest/_torch/visual_gen/modeling_v2/catalog/attention/test_sol_attention.py"
        )
    if op == "gate_up_swiglu_quack":
        catalog_consumers.add(
            "unittest/_torch/visual_gen/modeling_v2/catalog/gemm/test_bf16_gemm_quack.py"
        )
    assert catalog_consumers <= selected
    # A pytest node ID selects a case from the same registered consumer file.
    selected_files = {path.partition("::")[0] for path in selected}
    # A catalog change also selects the dependency check of every family that has one.
    models = REPO_ROOT / "tests/unittest/_torch/visual_gen/modeling_v2/models"
    dependency_checks = (
        {
            path.relative_to(REPO_ROOT / "tests").as_posix()
            for path in models.glob("*/test_dependencies.py")
        }
        if scope.startswith("catalog/")
        else set()
    )
    assert dependency_checks <= selected_files
    assert all(
        path == unit or path.startswith((unit + "/", "visual_gen/modeling_v2/minimax_h3/"))
        for path in selected_files - catalog_consumers - dependency_checks - {contracts}
    )


@pytest.mark.parametrize(
    "changed",
    [
        "cpp/cmake/modules/modeling_v2.cmake",
        "cpp/tensorrt_llm/modeling_v2/common/familyLibrary.version",
    ],
)
def test_shared_native_build_selects_visual_gen_native_tests(changed):
    selected = _visualgen_selection(changed)
    unit = "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3"
    assert {
        "unittest/_torch/visual_gen/test_native_cmake.py",
        "unittest/_torch/visual_gen/modeling_v2/catalog/activation/test_swiglu_block_fp8.py",
        f"{unit}/h3_pipeline/test_minimax_h3_pipeline.py",
        f"{unit}/fasth3/test_fasth3_pipeline.py",
    } <= selected


def test_shared_native_build_runs_all_visual_gen_for_unrouted_native_code(tmp_path):
    source = (
        tmp_path / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/plain/csrc/kernels/plain.cu"
    )
    source.parent.mkdir(parents=True)
    source.touch()
    entries = [
        "unittest/_torch/visual_gen/modeling_v2/models/plain/test_plain.py",
        "unittest/_torch/visual_gen/test_native_cmake.py",
    ]
    index = YAMLIndex()
    index.blocks = [Block("l0_b200", 0, {}, entries)]
    stages = {"B200-PyTorch-1": Stage("B200-PyTorch-1", "l0_b200", "x86_64", 1, 1)}
    rule = VisualGenRule(index, stages, tmp_path)
    result = rule.apply(PRInputs(["cpp/cmake/modules/modeling_v2.cmake"], {}))
    assert result is not None and result.scope == "visualgenonly"
    selected = {
        e for block in result.block_filters.values() for tests in block.values() for e in tests
    }
    assert selected == set(entries)


@pytest.mark.parametrize(
    ("path", "consumer", "unrelated"),
    [
        (
            "attention/backends/prims_ts/kernels/fmha_context/fmha_kernel.py",
            "catalog/attention/test_prims_dense_attention.py",
            "catalog/attention/test_cute_fmha.py",
        ),
        (
            "attention/kernels/sage_quant.py",
            "catalog/attention/test_prims_routed_attention.py",
            "catalog/attention/test_prims_dense_attention.py",
        ),
        (
            "kernels/blackwell/fp8_block_scale_low_m_gemm.py",
            "models/minimax_h3/ops/test_projection.py",
            "models/minimax_h3/ops/test_cute_bf16_gemm.py",
        ),
        (
            "custom_ops/torch_custom_ops.py",
            "models/minimax_h3/ops/test_projection.py",
            "models/minimax_h3/ops/test_cute_bf16_gemm.py",
        ),
        (
            "kernels/blackwell/low_m_mma_gemm.py",
            "models/minimax_h3/ops/test_low_m_mma_gemm.py",
            "models/minimax_h3/ops/test_cute_bf16_gemm.py",
        ),
        (
            "kernels/blackwell/utils.py",
            "models/minimax_h3/ops/test_low_m_mma_gemm.py",
            "catalog/attention/test_cute_fmha.py",
        ),
    ]
    + [
        (
            path,
            "models/minimax_h3/ops/test_cute_bf16_gemm.py",
            "catalog/attention/test_cute_fmha.py",
        )
        for path in (
            "custom_ops/cute_dsl_custom_ops.py",
            "custom_ops/cutedsl_matmul_heuristics.py",
            "kernels/blackwell/custom_pipeline.py",
            "kernels/blackwell/utils.py",
            "kernels/utils/gemm/sm100.py",
        )
    ],
)
def test_shared_llm_provider_adds_vg_tests_and_remains_in_coverage_residual(
    path, consumer, unrelated
):
    path = f"tensorrt_llm/_torch/{path}"
    index = YAMLIndex.load(REPO_ROOT / "tests/integration/test_lists/test-db")
    stages = parse_stages(
        REPO_ROOT / "jenkins/scripts/test_stage_configs.json", include_post_merge=True
    )
    selector = Selector(stages)
    pr = PRInputs([path], {})
    result = selector.run(pr, [VisualGenRule(index, stages, REPO_ROOT)])
    assert result.scope is None
    assert coverage_preflight(pr, selector.pairs, selector.handled) == ([path], "")
    assert len(selector.pairs) == 1
    rule_result = selector.pairs[0][1]
    selected = {entry for block in rule_result.block_filters.values() for entry in block}
    unit = "unittest/_torch/visual_gen/modeling_v2/"
    assert {
        unit + consumer,
        unit + "models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py",
        unit + "models/minimax_h3/fasth3/test_fasth3_pipeline.py",
        "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py",
    } <= selected
    assert unit + unrelated not in selected


@pytest.mark.parametrize(
    "path",
    [
        # Register torch.ops.trtllm.fused_moe and bf16_moe_runner: no Python import edge.
        "custom_ops/torch_custom_ops.py",
        "custom_ops/trtllm_gen_custom_ops.py",
        # V1 MoE modules that the trtllm-gen MoE path imports.
        "moe/fused_moe/quantization.py",
        "moe/fused_moe/routing.py",
        # Defines the row permutations that quantization.py re-exports.
        "moe/core/trtllm_gen/row_permutation.py",
    ],
)
def test_praxis_moe_provider_adds_praxis_tests_and_remains_in_coverage_residual(path):
    path = f"tensorrt_llm/_torch/{path}"
    index = YAMLIndex.load(REPO_ROOT / "tests/integration/test_lists/test-db")
    stages = parse_stages(
        REPO_ROOT / "jenkins/scripts/test_stage_configs.json", include_post_merge=True
    )
    selector = Selector(stages)
    pr = PRInputs([path], {})
    result = selector.run(pr, [VisualGenRule(index, stages, REPO_ROOT)])
    assert result.scope is None
    assert coverage_preflight(pr, selector.pairs, selector.handled) == ([path], "")
    assert len(selector.pairs) == 1
    rule_result = selector.pairs[0][1]
    selected = {entry for block in rule_result.block_filters.values() for entry in block}
    unit = "unittest/_torch/visual_gen/modeling_v2/models/praxis/"
    quality = "visual_gen/modeling_v2/praxis/praxis1/"
    assert {
        unit + "ops/test_moe_kernels.py",
        unit + "components/test_kernel_paths.py",
        quality + "test_smoke.py::test_policy_calls",
        quality + "test_serve.py::test_videos_sync",
        "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py",
    } <= selected
    assert unit + "ops/test_window_attention.py" not in selected


@pytest.mark.parametrize(
    ("provider", "test_name"),
    [
        ("cute_dsl_kernels/blackwell/sol_attn/sm100/mainloop.py", "test_sol_attention.py"),
        ("attention/backends/sparse/sol/kernels.py", "test_sol_predictor.py"),
    ],
)
def test_shared_visualgen_kernel_selects_catalog_and_legacy_consumers(provider, test_name):
    selected = _visualgen_selection(f"tensorrt_llm/_torch/visual_gen/{provider}")
    assert {
        f"unittest/_torch/visual_gen/sparse_attention/sol/{test_name}",
        f"unittest/_torch/visual_gen/modeling_v2/catalog/attention/{test_name}",
        "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py",
        "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py",
    } <= selected


@pytest.mark.parametrize(
    ("source", "legacy_test"),
    [
        ("ulysses_ce_context.py", "test_warmup.py"),
        ("parallel/ulysses_ce_exchange.py", "test_warmup.py"),
        ("parallel/ulysses_head_plan.py", "test_visual_gen_args.py"),
    ],
)
def test_shared_ulysses_ce_source_selects_legacy_and_v2_consumers(
    source: str, legacy_test: str
) -> None:
    selected = _visualgen_selection(f"tensorrt_llm/_torch/visual_gen/{source}")
    unit = "unittest/_torch/visual_gen/"
    assert {
        unit + "multi_gpu/test_ulysses_attention.py",
        unit + legacy_test,
        unit + "modeling_v2/models/minimax_h3/test_dependencies.py",
        unit + "modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py",
        "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py",
    } <= selected
    if source != "parallel/ulysses_head_plan.py":
        assert unit + "modeling_v2/catalog/comm/test_ulysses_ce_exchange.py" in selected
    quality = "visual_gen/modeling_v2/minimax_h3/h3_pipeline/test_parallel_quality.py"
    assert any(entry.startswith(quality) for entry in selected)
    assert (
        "examples/visual_gen/test_visual_gen_multi_gpu.py::test_wan22_t2v_ce_lpips_against_golden"
        in selected
    )
    assert unit + "multi_gpu/test_flux_ulysses.py" not in selected
    assert unit + "modeling_v2/catalog/attention/test_cute_fmha.py" not in selected


def test_shared_ulysses_ce_source_selects_only_importing_family_dependency_checks(
    tmp_path: Path,
) -> None:
    source_root = "tensorrt_llm/_torch/visual_gen/modeling_v2/models"
    unit_root = "unittest/_torch/visual_gen/modeling_v2/models"
    ce_source = "tensorrt_llm/_torch/visual_gen/parallel/ulysses_ce_exchange.py"
    ce_catalog = "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/comm/ulysses_ce_exchange.py"
    ce_import = (
        "from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm."
        "ulysses_ce_exchange import ulysses_ce_exchange\n"
    )
    for name, content in {
        ce_source: "def ulysses_ce_exchange(): pass\n",
        ce_catalog: (
            "from tensorrt_llm._torch.visual_gen.parallel.ulysses_ce_exchange "
            "import ulysses_ce_exchange\n"
        ),
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    entries = []
    for family, imports in (("future_ce", ce_import), ("unrelated", "")):
        files = {
            f"{source_root}/{family}/pipeline_registry.py": (
                "from .target.pipeline import Pipeline\ndef route(config):\n    return Pipeline\n"
            ),
            f"{source_root}/{family}/target/pipeline.py": f"{imports}class Pipeline: pass\n",
            f"tests/{unit_root}/{family}/test_dependencies.py": "",
        }
        for name, content in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        entries.append(f"{unit_root}/{family}/test_dependencies.py")

    contract = "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py"
    index = YAMLIndex()
    index.blocks = [
        Block("l0_b200", 0, {}, entries),
        Block("l0_cpu", 0, {}, [contract]),
    ]
    stages = {
        "B200-PyTorch-1": Stage("B200-PyTorch-1", "l0_b200", "x86_64", 1, 1),
        "CPU-Generic-x86-1": Stage("CPU-Generic-x86-1", "l0_cpu", "x86_64", 1, 1),
    }
    result = VisualGenRule(index, stages, tmp_path).apply(PRInputs([ce_source], {}))
    assert result is not None and result.scope == "visualgenonly"
    selected = {entry for block in result.block_filters.values() for entry in block}
    assert f"{unit_root}/future_ce/test_dependencies.py" in selected
    assert f"{unit_root}/unrelated/test_dependencies.py" not in selected


@pytest.mark.parametrize("source", ["_wait_many.py", "ce_transport.py", "symm_mem_pool.py"])
def test_generic_ce_source_keeps_broad_visualgen_selection(source: str) -> None:
    selected = _visualgen_selection(f"tensorrt_llm/_torch/visual_gen/parallel/{source}")
    assert "unittest/_torch/visual_gen/multi_gpu/test_flux_ulysses.py" in selected
    catalog = "unittest/_torch/visual_gen/modeling_v2/catalog/comm/test_ulysses_ce_exchange.py"
    assert catalog in selected
    assert "unittest/_torch/modeling_v2/test_modeling_v2_contracts.py" in selected


def test_visualgen_native_header_change_selects_the_attribution_check():
    selected = _visualgen_selection(
        "tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/activation/csrc/swigluBlockFp8.h"
    )
    assert "unittest/_torch/modeling_v2/test_modeling_v2_native_attribution.py" in selected


def test_visualgen_h3_target_change_selects_dependency_check():
    selected = _visualgen_selection(
        "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/fasth3/schedule.py"
    )
    assert (
        "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py" in selected
    )


def test_visualgen_eval_change_retains_evaluate_directory_batch():
    selected = _visualgen_selection("scripts/visualgen_eval/visual_gen_lpips_score_eval.py")
    assert "unittest/evaluate/visual_gen" in selected


def test_visualgen_single_file_edit_respects_ignore_and_keeps_one_cpu_split():
    from cbts.blocks import _kept_entries_for_stage, compute_stage_split_counts, load_durations

    index = YAMLIndex.load(REPO_ROOT / "tests/integration/test_lists/test-db")
    stages = parse_stages(REPO_ROOT / "jenkins/scripts/test_stage_configs.json")
    durations = load_durations(REPO_ROOT / "tests/integration/defs/.test_durations")
    block_by_key = {(b.yaml_stem, b.block_index): b for b in index.blocks}

    # Editing one V1 root test selects only its covering directory entry on 1 split,
    # not the ignored sibling entries (executor_lifecycle, multi_gpu, sparse_attention, etc.).
    rule = CbtsTestsDefRule(index, stages, REPO_ROOT)
    res_v1 = rule.apply(PRInputs(["tests/unittest/_torch/visual_gen/test_flux3_pipeline.py"], {}))
    assert res_v1 is not None
    x86_entries = _kept_entries_for_stage(
        block_by_key, stages["CPU-Generic-x86-1"], res_v1.block_filters
    )
    assert len(x86_entries) == 1
    assert x86_entries[0].startswith("unittest/_torch/visual_gen/ ")
    splits = compute_stage_split_counts(
        index, stages, res_v1.affected_stages, res_v1.block_filters, durations
    )
    assert splits["CPU-Generic-x86-1"] == 1
    assert splits["CPU-Generic-arm-1"] == 1

    # Editing a B200-only Modeling V2 test must not match the ignored V1 root batch or start ARM CPU stages.
    res_rope = rule.apply(
        PRInputs(
            ["tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_rope.py"], {}
        )
    )
    assert res_rope is not None
    assert not any(s.startswith("CPU-Generic-arm-") for s in res_rope.affected_stages)

    # Selecting a --ignore directory batch must not pull in its excluded siblings on B200.
    vg_rule = VisualGenRule(index, stages, REPO_ROOT)
    res_quack = vg_rule.apply(
        PRInputs(
            ["tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/gemm/gate_up_swiglu_quack.py"], {}
        )
    )
    assert res_quack is not None
    b200_stage = next(
        s
        for s in sorted(res_quack.affected_stages)
        if "B200" in s and "PyTorch-1" in s and "GPUs" not in s
    )
    b200_kept = set(
        _kept_entries_for_stage(block_by_key, stages[b200_stage], res_quack.block_filters)
    )
    assert (
        "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_trtllm_attention.py"
        not in b200_kept
    )
    # Other ignored siblings may still be selected by a direct dependency.
    assert (
        "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_cute_bf16_gemm.py"
        not in b200_kept
    )
