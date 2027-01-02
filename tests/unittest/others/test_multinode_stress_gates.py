# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for post-stress log, request and acceptance gates."""

import ast
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from glob import glob
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from jsonschema import Draft202012Validator
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from test_common.error_utils import is_benign_line

pytestmark = pytest.mark.cpu_only
_CONFIG_DIR = (
    Path(__file__).resolve().parents[2] / "integration/defs/stress_test/disaggregated/configs"
)


@pytest.fixture
def gates() -> SimpleNamespace:
    # Execute the actual helpers without importing GPU-dependent integration fixtures.
    definitions = Path(__file__).resolve().parents[2] / "integration" / "defs"
    namespace = {
        "os": os,
        "shutil": shutil,
        "glob": glob,
        "pd": pd,
        "Path": Path,
        "json": json,
        "deque": deque,
        "logger": logging.getLogger(__name__),
        "is_benign_line": is_benign_line,
        "pytest": pytest,
        "time": time,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "SimpleNamespace": SimpleNamespace,
        "_Cluster": SimpleNamespace,
        "math": math,
        "yaml": yaml,
        "dataclass": dataclass,
        "Any": Any,
        "Optional": Optional,
        "PerformanceParams": SimpleNamespace(
            input_len_mean=64, input_len_std=16, output_len_mean=128, output_len_std=32
        ),
        "PRODUCTION_CLUSTER_TIMINGS": {},
    }
    sources = {
        "disaggregated/test_disaggregated.py": {
            "_FATAL_LOG_PATTERNS",
            "scan_logs_for_fatal_errors",
            "print_first_fatal_log_context",
            "run_disaggregated_aiperf",
        },
        "stress_test/disaggregated/test_multinode.py": {
            "_generation_counters",
            "_check_kv_progress",
            "_check_aiperf_request_counts",
            "_check_accuracy",
            "_Workload",
            "_AccuracyConfig",
            "_StressConfig",
        },
        "stress_test/stress_test.py": {
            "aiperf_export_concurrency",
            "aiperf_export_model_name",
            "create_aiperf_command",
            "extract_stress_test_metrics",
        },
    }
    for relative_path, names in sources.items():
        path = definitions / relative_path
        nodes = []
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in names for target in node.targets
            ):
                nodes.append(node)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def test_recovered_autotuner_oom_is_not_fatal(
    gates: SimpleNamespace, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log_path = tmp_path / "worker.log"
    log_path.write_text("[Autotuner] Single-pair run failed: CUDA out of memory\n")
    processes = [SimpleNamespace(log_path=str(log_path))]
    assert gates.scan_logs_for_fatal_errors(processes) == {}
    gates.print_first_fatal_log_context(processes)
    assert not caplog.records

    with log_path.open("a") as log:
        log.write("RuntimeError: CUDA out of memory\nHang detected on rank 0\n")
    assert gates.scan_logs_for_fatal_errors(processes) == {
        str(log_path): {"out of memory": 1, "Hang detected on rank": 1}
    }
    gates.print_first_fatal_log_context(processes)
    assert "at line 2" in caplog.records[0].message


def test_generation_counters(gates: SimpleNamespace, tmp_path: Path) -> None:
    metrics = tmp_path / "metrics"
    metrics.write_text(
        "# TYPE trtllm_request_success_total counter\n"
        'trtllm_request_success_total{finish_reason="stop"} 2\n'
        'trtllm_request_success_total{finish_reason="length"} 510\n'
        "# TYPE trtllm_kv_cache_transfer_bytes_total counter\n"
        'trtllm_kv_cache_transfer_bytes_total{model="mistral"} 4.096e+03\n'
    )
    assert gates._generation_counters(metrics.as_uri()) == (512, 4096)
    metrics.write_text("trtllm_request_success_total 512\n")
    assert gates._generation_counters(metrics.as_uri()) == (512, 0)
    metrics.write_text("")
    with pytest.raises(AssertionError, match="Missing trtllm_request_success_total"):
        gates._generation_counters(metrics.as_uri())


def test_kv_progress(gates: SimpleNamespace) -> None:
    # Two warmups, an idle startup interval, then 50,000 successful requests.
    samples = [(2, 100), (2, 100), (514, 200), (1026, 300), (49666, 400), (50002, 500)]
    gates._check_kv_progress(samples, 50000, 50000)
    for index in (2, 3, 5):
        stalled = samples.copy()
        stalled[index] = samples[index][0], samples[index - 1][1]
        with pytest.raises(AssertionError, match="No KV bytes"):
            gates._check_kv_progress(stalled, 50000, 50000)
    with pytest.raises(AssertionError, match="decreased"):
        gates._check_kv_progress([*samples, (50002, 0)], 50000, 50000)
    with pytest.raises(AssertionError, match="covered"):
        gates._check_kv_progress(samples[:-1], 50000, 50000)
    with pytest.raises(AssertionError, match="Insufficient"):
        gates._check_kv_progress([samples[0], samples[-1], samples[-1]], 50000, 50000)


def test_kv_progress_with_cancellations(gates: SimpleNamespace) -> None:
    for completed in (44900, 44901, 50000):
        gates._check_kv_progress([(0, 0), (100, 200), (completed, 300)], 44900, 50000)
    for completed in (44899, 50001):
        with pytest.raises(AssertionError, match="covered"):
            gates._check_kv_progress([(0, 0), (100, 200), (completed, 300)], 44900, 50000)
    with pytest.raises(AssertionError, match="No KV bytes"):
        gates._check_kv_progress([(0, 0), (100, 200), (44900, 200)], 44900, 50000)


@pytest.fixture
def minimax_workload(gates: SimpleNamespace):
    return gates._StressConfig.from_yaml(_CONFIG_DIR / "minimax_m31_flash_1p1d_dep4.yaml").stress


@pytest.mark.parametrize(
    ("cancelled", "successful", "errors", "failure"),
    [
        (5100, 44900, 0, None),
        (4500, 40500, 0, "45000 requests; expected exactly 50000"),
        (5100, 44899, 0, "49999 requests; expected exactly 50000"),
        (5100, 44901, 0, "50001 requests; expected exactly 50000"),
        (9999, 40000, 1, None),
        (49999, 1, 0, "1 successful requests"),
        (10000, 39999, 1, "39999 successful requests"),
        (2499, 47501, 0, "2499 cancelled requests"),
    ],
)
def test_request_coverage(
    gates: SimpleNamespace,
    minimax_workload,
    tmp_path: Path,
    cancelled: int,
    successful: int,
    errors: int,
    failure: str | None,
) -> None:
    cancellation = {"code": 499, "type": "RequestCancellationError"}
    with (tmp_path / "profile_export.jsonl").open("w") as stream:
        for count, error in (
            (cancelled, cancellation),
            (successful, None),
            (errors, {"code": 500}),
        ):
            stream.write((json.dumps({"metrics": {}, "error": error}) + "\n") * count)
    if failure is None:
        assert gates._check_aiperf_request_counts(tmp_path, minimax_workload) == successful
    else:
        with pytest.raises(AssertionError, match=failure):
            gates._check_aiperf_request_counts(tmp_path, minimax_workload)


def test_metadata_cancellations_are_not_successes(
    gates: SimpleNamespace, minimax_workload, tmp_path: Path
) -> None:
    workload = replace(
        minimax_workload, request_count=1, min_cancelled_requests=0, min_successful_requests=1
    )
    record = {"metrics": {}, "metadata": {"was_cancelled": True}}
    (tmp_path / "profile_export.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(AssertionError, match="0 successful requests"):
        gates._check_aiperf_request_counts(tmp_path, workload)


@pytest.mark.parametrize("path", sorted(_CONFIG_DIR.glob("*.yaml")), ids=lambda path: path.stem)
def test_complete_export_required_without_minima(
    gates: SimpleNamespace, path: Path, tmp_path: Path
) -> None:
    workload = replace(
        gates._StressConfig.from_yaml(path).stress,
        request_count=10,
        min_cancelled_requests=None,
        min_successful_requests=0,
    )
    export = tmp_path / "profile_export.jsonl"
    export.write_text('{"metrics": {}}\n' * 9 + "{}\n")
    with pytest.raises(AssertionError, match="9 requests; expected exactly 10"):
        gates._check_aiperf_request_counts(tmp_path, workload)
    export.write_text('{"metrics": {}}\n' * 10)
    gates._check_aiperf_request_counts(tmp_path, workload)


@pytest.mark.parametrize(
    (
        "average",
        "plain_tokens",
        "minimum",
        "expected",
        "threshold",
        "failure",
        "completion_error",
        "apply_chat_template",
        "plain_finish_reason",
    ),
    [
        (
            None,
            6,
            1.7,
            None,
            90.05,
            "Missing speculative counters without non-speculative",
            False,
            True,
            "length",
        ),
        (
            3.4,
            6,
            1.7,
            None,
            90.05,
            "Missing speculative counters without non-speculative",
            False,
            True,
            "length",
        ),
        (1, 6, 1.7, 1.75, 90.05, None, False, True, "length"),
        (1, 6, 1.8, None, 90.05, "Acceptance length 1.750 < 1.8", False, True, "length"),
        (0, 1, 3.0, 3.0, None, None, False, True, "length"),
        (None, 6, None, None, 90.05, None, False, False, "stop"),
        (None, 6, None, None, None, "completion failed", True, True, "length"),
    ],
    ids=[
        "unexplained-missing",
        "unexplained-average",
        "weighted-pass",
        "weighted-fail",
        "singleton",
        "disabled",
        "completion-failure",
    ],
)
def test_accuracy_acceptance_gate(
    gates: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    average: float | None,
    plain_tokens: int,
    minimum: float | None,
    expected: float | None,
    threshold: float | None,
    failure: str | None,
    completion_error: bool,
    apply_chat_template: bool,
    plain_finish_reason: str,
) -> None:
    def create_completion(*, prompt: str, **kwargs: object) -> SimpleNamespace:
        if completion_error:
            raise OSError("completion failed")
        speculative = prompt == "spec"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    text="answer",
                    finish_reason="stop" if speculative else plain_finish_reason,
                    speculative_decoding={"num_spec_steps": 2, "total_accepted_draft_tokens": 6}
                    if speculative and minimum is not None
                    else None,
                    avg_decoded_tokens_per_iter=average,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=len(prompt), completion_tokens=8 if speculative else plain_tokens
            ),
        )

    client = Mock(completions=SimpleNamespace(create=create_completion))
    openai = Mock()
    openai.return_value.__enter__ = Mock(return_value=client)
    openai.return_value.__exit__ = Mock(return_value=False)
    submitting_thread = threading.get_ident()

    def encode(prompt: str, **kwargs: object) -> list[str]:
        assert threading.get_ident() == submitting_thread, "prompt encoded off the caller thread"
        return list(prompt)

    tokenizer = SimpleNamespace(encode=encode)

    def evaluate(llm: SimpleNamespace, sampling_params: SimpleNamespace, **kwargs: object) -> float:
        futures = [llm.generate_async(prompt, sampling_params) for prompt in ("spec", "plain")]
        assert [future.result().outputs[0].text for future in futures] == ["answer", "answer"]
        return 95.0

    task = Mock()
    task.EVALUATE_KWARGS = {}
    task.METRIC_NAME = "accuracy"
    task.ALPHA, task.BETA, task.SIGMA, task.HIGHER_IS_BETTER = 0.05, 0.2, 50, True
    task.evaluate.side_effect = evaluate
    evaluator = SimpleNamespace(
        num_samples=2,
        task_dict={"gsm8k": Mock(config=SimpleNamespace(generation_kwargs={}))},
        evaluate=evaluate,
    )
    task.create_evaluator.return_value = evaluator

    def sampling_params(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(top_p=1, seed=0, stop=None, add_special_tokens=True, **kwargs)

    computed_threshold = 88.0
    hypothesis = SimpleNamespace(threshold=None, report=Mock(), assert_passing=Mock())

    def hypothesis_params(**kwargs: object) -> SimpleNamespace:
        configured = kwargs["threshold"]
        hypothesis.threshold = computed_threshold if configured is None else configured
        return hypothesis

    hypothesis_params_mock = Mock(side_effect=hypothesis_params)
    for name, attributes in {
        "openai": {"OpenAI": openai},
        "defs.accuracy.accuracy_core": {
            "GSM8K": Mock(return_value=task),
            "HypothesisTestingParams": hypothesis_params_mock,
        },
        "tensorrt_llm.llmapi": {"SamplingParams": sampling_params},
        "tensorrt_llm.llmapi.llm_args": {
            "LlmArgs": Mock(return_value=SimpleNamespace(quant_config=SimpleNamespace()))
        },
        "tensorrt_llm.tokenizer": {
            "load_hf_tokenizer": lambda *args: tokenizer,
            "load_custom_tokenizer": Mock(),
        },
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(
        gates._check_accuracy.__globals__,
        "_worker_config",
        lambda *args, **kwargs: {"max_batch_size": 2},
    )
    cluster = SimpleNamespace(
        model_path="unused-model",
        artifacts=tmp_path,
        check=Mock(),
        budget=SimpleNamespace(timeout=lambda phase: 60),
        config=SimpleNamespace(
            timeouts={"accuracy": 60},
            stress=SimpleNamespace(concurrency=2, input_len_mean=8, output_len_mean=16),
            accuracy=SimpleNamespace(
                model_name="unused-model",
                request_count=2,
                max_retries=0,
                quant_algo=None,
                ref_accuracy=95.0,
                threshold=threshold,
                scores_filter=None,
                apply_chat_template=apply_chat_template,
                min_acceptance_length=minimum,
            ),
        ),
    )
    if failure is not None:
        with pytest.raises(OSError if completion_error else AssertionError, match=failure):
            gates._check_accuracy(cluster, "http://unused")
        assert not (tmp_path / "accuracy.json").exists()
    else:
        gates._check_accuracy(cluster, "http://unused")
        summary = json.loads((tmp_path / "accuracy.json").read_text())
        assert summary["score"] == 95.0
        assert summary["task"] == "gsm8k"
        assert summary["apply_chat_template"] is apply_chat_template
        assert summary["length_limited_requests"] == int(plain_finish_reason == "length")
        assert summary["ref_accuracy"] == 95.0
        assert summary["threshold"] == (computed_threshold if threshold is None else threshold)
        if minimum is None:
            assert "acceptance_length" not in summary
        else:
            assert summary["acceptance_length"] == pytest.approx(expected)
            assert summary["acceptance_request_count"] == 2
            assert summary["non_speculative_request_count"] == 1
    assert task.create_evaluator.call_args.args[1]["apply_chat_template"] is apply_chat_template
    hypothesis_kwargs = hypothesis_params_mock.call_args.kwargs
    assert (hypothesis_kwargs["ref_accuracy"], hypothesis_kwargs["threshold"]) == (95.0, threshold)
    openai.assert_called_once_with(api_key="unused", base_url="http://unused/v1", max_retries=0)
    if failure is None:
        hypothesis.assert_passing.assert_called_once_with(95.0)


@pytest.fixture(scope="module")
def serve_config_validator() -> Draft202012Validator:
    path = (
        Path(__file__).resolve().parents[3] / "tensorrt_llm/schemas/trtllm-serve-config.schema.json"
    )
    return Draft202012Validator(json.loads(path.read_text()))


@pytest.mark.parametrize("path", sorted(_CONFIG_DIR.glob("*.yaml")), ids=lambda path: path.stem)
def test_multinode_stress_yaml(
    gates: SimpleNamespace, path: Path, serve_config_validator: Draft202012Validator
) -> None:
    config = gates._StressConfig.from_yaml(path)
    assert config.accuracy.max_retries == 0
    assert config.generation_config["return_perf_metrics"] is True
    for overrides in (config.context_config, config.generation_config):
        worker = {**config.worker_config, **overrides}
        serve_config_validator.validate(worker)
        assert worker["kv_cache_config"]["enable_block_reuse"] is False
    source = ast.parse((path.parent.parent / "test_multinode.py").read_text())
    case = next(
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == f"test_{path.stem}"
    )
    module_marks = next(
        node.value.elts
        for node in source.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "pytestmark"
        and isinstance(node.value, ast.List)
    )
    # Match pytest's get_closest_marker precedence for per-case overrides.
    timeout = next(
        ast.literal_eval(marker.args[0])
        for marker in [*case.decorator_list, *module_marks]
        if isinstance(marker, ast.Call)
        and isinstance(marker.func, ast.Attribute)
        and marker.func.attr == "timeout"
    )
    assert config.timeouts["case"] <= timeout


@pytest.mark.parametrize("value", [1, "true", None])
def test_invalid_chat_template_flag(gates: SimpleNamespace, value: object) -> None:
    with pytest.raises(ValueError, match="Accuracy apply_chat_template must be boolean"):
        gates._AccuracyConfig(
            model_name="unused-model", ref_accuracy=95.0, apply_chat_template=value
        )


@pytest.mark.parametrize("minimum", [0.9, -1, float("nan"), float("inf"), True, "3"])
def test_invalid_acceptance_floor(gates: SimpleNamespace, minimum: object) -> None:
    accuracy = yaml.safe_load((_CONFIG_DIR / "deepseek_v41_flash_1p1d_dep4.yaml").read_text())[
        "accuracy"
    ]
    accuracy["min_acceptance_length"] = minimum
    with pytest.raises(ValueError, match="min_acceptance_length must be finite and at least 1"):
        gates._AccuracyConfig(**accuracy)


@pytest.mark.parametrize("missing", ["speculative_config", "per_request_spec_decode_stats"])
def test_acceptance_requires_generation_evidence(
    gates: SimpleNamespace, tmp_path: Path, missing: str
) -> None:
    data = yaml.safe_load((_CONFIG_DIR / "deepseek_v41_flash_1p1d_dep4.yaml").read_text())
    data["generation_config"][missing] = None
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(
        ValueError, match="Acceptance checking requires speculation and per-request counters"
    ):
        gates._StressConfig.from_yaml(path)


def _assert_requires_hostname_fix(spec: SpecifierSet) -> None:
    assert spec, "aiperf requirement must constrain the version"
    min_fixed = Version("0.14.0")
    for broken in ("0.8.0", "0.9.0", "0.13.0", "0.13.99"):
        assert Version(broken) not in spec, f"spec {spec} allows broken aiperf {broken}"
    lower_bounds = [s for s in spec if s.operator in (">=", ">", "==", "===", "~=")]
    assert lower_bounds and all(
        Version(s.version.rstrip(".*")) >= min_fixed for s in lower_bounds
    ), f"spec {spec} must require aiperf >= {min_fixed}"


def test_aiperf_pins_include_hostname_default_fix() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for rel_path, check_marker in (
        ("requirements-dev.txt", True),
        ("examples/serve/requirements.txt", False),
    ):
        req_line = next(
            line.split("#", 1)[0].strip()
            for line in (repo_root / rel_path).read_text().splitlines()
            if line.split("#", 1)[0].strip().startswith("aiperf")
        )
        req = Requirement(req_line)
        assert req.name == "aiperf"
        _assert_requires_hostname_fix(req.specifier)
        if check_marker:
            assert req.marker is not None
            assert req.marker.evaluate({"python_version": "3.11"}) is True
            assert req.marker.evaluate({"python_version": "3.13"}) is True

    bench_script = (
        repo_root / "examples/disaggregated/slurm/benchmark/run_benchmark_aiperf.sh"
    ).read_text()
    match = re.search(r"pip\s+install[^\n]*['\"]?(aiperf[^'\"\s]+)['\"]?", bench_script)
    assert match is not None
    bench_req = Requirement(match.group(1))
    assert bench_req.name == "aiperf"
    _assert_requires_hostname_fix(bench_req.specifier)


def _write_wheel(
    wheel_dir: Path,
    name: str,
    version: str,
    requires: tuple[str, ...] = (),
    extra_files: dict[str, str] | None = None,
) -> Path:
    whl = wheel_dir / f"{name}-{version}-py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"
    req_lines = "".join(f"Requires-Dist: {req}\n" for req in requires)
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr(f"{name}/__init__.py", f'__version__ = "{version}"\n')
        for rel, content in (extra_files or {}).items():
            zf.writestr(rel, content)
        zf.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{req_lines}",
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        zf.writestr(f"{dist_info}/RECORD", "")
    return whl


@pytest.mark.parametrize("pip_mode", ["user", "target", "target_satisfied"])
def test_slurm_benchmark_script_isolates_aiperf_install(tmp_path: Path, pip_mode: str) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "examples/disaggregated/slurm/benchmark/run_benchmark_aiperf.sh"
    base_python = Path(getattr(sys, "_base_executable", sys.executable))

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    dep_old = _write_wheel(wheel_dir, "dep_shared", "3.13.5")
    dep_new = _write_wheel(wheel_dir, "dep_shared", "3.14.5")
    probe_main = (
        "import json, os, pathlib, subprocess, sys, aiperf, dep_shared\n"
        "tok = None\n"
        "if os.environ.get('EXPECT_TOKENIZER_DEP') == '1':\n"
        "    import tokenizer_dep\n"
        "    tok = tokenizer_dep.TOKENIZER_TAG\n"
        "worker = json.loads(subprocess.check_output([\n"
        "    sys.executable, '-c',\n"
        "    'import json, os, aiperf, dep_shared; '\n"
        "    'tok = (__import__(\"tokenizer_dep\").TOKENIZER_TAG '\n"
        '    \'if os.environ.get("EXPECT_TOKENIZER_DEP") == "1" else None); \'\n'
        "    'print(json.dumps({'\n"
        '    \'"aiperf": aiperf.__version__, "aiperf_file": aiperf.__file__, \'\n'
        '    \'"dep": dep_shared.__version__, "dep_file": dep_shared.__file__, \'\n'
        "    '\"tokenizer_dep\": tok}))',\n"
        "], text=True))\n"
        "pathlib.Path(os.environ['TEST_PROFILE_LOG']).write_text(json.dumps({\n"
        "    'aiperf': aiperf.__version__,\n"
        "    'aiperf_file': aiperf.__file__,\n"
        "    'dep': dep_shared.__version__,\n"
        "    'dep_file': dep_shared.__file__,\n"
        "    'tokenizer_dep': tok,\n"
        "    'worker': worker,\n"
        "}))\n"
    )
    aiperf_old = _write_wheel(
        wheel_dir, "aiperf", "0.8.0", ("dep_shared>=3.13",), {"aiperf/__main__.py": probe_main}
    )
    aiperf_new = _write_wheel(
        wheel_dir,
        "aiperf",
        "0.14.0",
        ("dep_shared>=3.14",),
        {"aiperf/__main__.py": probe_main},
    )

    user_base = tmp_path / "user_base"
    user_site = Path(sysconfig.get_path("purelib", "posix_user", vars={"userbase": str(user_base)}))
    user_site.mkdir(parents=True)
    initial_user_wheels = (
        (aiperf_new, dep_new) if pip_mode == "target_satisfied" else (aiperf_old, dep_old)
    )
    for whl in initial_user_wheels:
        with zipfile.ZipFile(whl) as zf:
            zf.extractall(user_site)

    stub_dir = user_site / "tensorrt_llm/serve/scripts"
    stub_dir.mkdir(parents=True)
    for pkg in (
        user_site / "tensorrt_llm/__init__.py",
        user_site / "tensorrt_llm/serve/__init__.py",
        stub_dir / "__init__.py",
    ):
        pkg.write_text("")
    (stub_dir / "benchmark_serving.py").write_text(
        "import json, os, pathlib, aiperf, dep_shared\n"
        "pathlib.Path(os.environ['TEST_WARMUP_LOG']).write_text(json.dumps({\n"
        "    'aiperf': aiperf.__version__,\n"
        "    'dep': dep_shared.__version__,\n"
        "    'dep_file': dep_shared.__file__,\n"
        "}))\n"
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").symlink_to(base_python)
    (bin_dir / "python3").symlink_to(base_python)
    pip_shim = bin_dir / "pip"
    pip_shim.write_text(f'#!/bin/sh\nexec "{base_python}" -m pip "$@"\n')
    pip_shim.chmod(0o755)

    shared_target = tmp_path / "shared_target"
    shared_target.mkdir()
    uses_target = pip_mode in ("target", "target_satisfied")
    if pip_mode == "target":
        for whl in (aiperf_old, dep_old):
            with zipfile.ZipFile(whl) as zf:
                zf.extractall(shared_target)
    elif pip_mode == "target_satisfied":
        # Bare source checkout on PYTHONPATH (no dist-info metadata).
        with zipfile.ZipFile(aiperf_old) as zf:
            for member in zf.namelist():
                if not member.startswith("aiperf-"):
                    zf.extract(member, shared_target)
        with zipfile.ZipFile(dep_old) as zf:
            for member in zf.namelist():
                if not member.startswith("dep_shared-"):
                    zf.extract(member, shared_target)
    if uses_target:
        (shared_target / "tokenizer_dep.py").write_text('TOKENIZER_TAG = "from_pythonpath"\n')

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    with zipfile.ZipFile(aiperf_old) as zf:
        zf.extractall(work_dir)

    pip_conf = tmp_path / "pip.conf"
    install_cfg = "user = true" if pip_mode == "user" else f"target = {shared_target}"
    pip_conf.write_text(
        f"[global]\nno-index = true\nfind-links = {wheel_dir}\n[install]\n{install_cfg}\n"
    )

    tmp_root = tmp_path / "venv_tmp"
    tmp_root.mkdir()
    log_path = tmp_path / "logs"
    profile_log = tmp_path / "profile.json"
    warmup_log = tmp_path / "warmup.json"

    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "PYTHON"))}
    env.update(
        {
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "PYTHONUSERBASE": str(user_base),
            "PIP_CONFIG_FILE": str(pip_conf),
            "SLURM_PROCID": "0",
            "TMPDIR": str(tmp_root),
            "TEST_PROFILE_LOG": str(profile_log),
            "TEST_WARMUP_LOG": str(warmup_log),
        }
    )
    if uses_target:
        env["PYTHONPATH"] = str(shared_target)
        env["EXPECT_TOKENIZER_DEP"] = "1"

    proc = subprocess.run(
        [
            "bash",
            str(script),
            "test-model",
            "dataset.jsonl",
            "1",
            "1",
            "8",
            "true",
            str(log_path),
            "127.0.0.1",
            "8000",
            "1",
        ],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    profile_info = json.loads(profile_log.read_text())
    assert profile_info["aiperf"] == "0.14.0"
    assert profile_info["dep"] == "3.14.5"
    assert Path(profile_info["aiperf_file"]).is_relative_to(tmp_root)
    assert Path(profile_info["dep_file"]).is_relative_to(tmp_root)
    assert profile_info["worker"]["aiperf"] == "0.14.0"
    assert profile_info["worker"]["dep"] == "3.14.5"
    assert Path(profile_info["worker"]["aiperf_file"]).is_relative_to(tmp_root)
    assert Path(profile_info["worker"]["dep_file"]).is_relative_to(tmp_root)
    if uses_target:
        assert profile_info["tokenizer_dep"] == "from_pythonpath"
        assert profile_info["worker"]["tokenizer_dep"] == "from_pythonpath"

    warmup_info = json.loads(warmup_log.read_text())
    expected_shared = shared_target if uses_target else user_site
    assert warmup_info["aiperf"] == "0.8.0"
    assert warmup_info["dep"] == "3.13.5"
    assert Path(warmup_info["dep_file"]).is_relative_to(expected_shared)

    assert list(tmp_root.iterdir()) == []
    if pip_mode == "user":
        assert list(shared_target.iterdir()) == []
    else:
        assert not list(shared_target.glob("aiperf-0.14.0*"))
        assert not list(shared_target.glob("dep_shared-3.14.5*"))
    post_exit = json.loads(
        subprocess.check_output(
            [
                str(base_python),
                "-c",
                "import json, aiperf, dep_shared; "
                "print(json.dumps({'aiperf': aiperf.__version__, 'aiperf_file': aiperf.__file__, "
                "'dep': dep_shared.__version__}))",
            ],
            cwd=str(tmp_path),
            env=env,
            text=True,
        )
    )
    assert post_exit["aiperf"] == "0.8.0"
    assert post_exit["dep"] == "3.13.5"
    assert Path(post_exit["aiperf_file"]).is_relative_to(expected_shared)


def test_extract_stress_test_metrics_handles_014_and_legacy_exports(
    gates: SimpleNamespace, tmp_path: Path
) -> None:
    for label, make_config in (
        (
            "aiperf_014",
            lambda c: {
                "models": {"items": [{"name": "Qwen3-0.6B"}]},
                "phases": [
                    {"name": "warmup", "exclude_from_results": True, "concurrency": 2},
                    {"name": "profiling", "kind": "profiling", "concurrency": c},
                ],
            },
        ),
        (
            "legacy",
            lambda c: {
                "endpoint": {"model_names": ["Qwen3-0.6B"]},
                "loadgen": {"concurrency": c},
            },
        ),
        (
            "perf_analyzer",
            lambda c: {
                "model_names": ["Qwen3-0.6B"],
                "perf_analyzer": {"stimulus": {"concurrency": c}},
            },
        ),
    ):
        root = tmp_path / label
        # One conventionally named dir and one custom dir for the same model:
        # fallback model attribution must group both under Qwen3-0.6B.
        dirs = [
            (root / "Qwen3-0.6B-openai-completions-concurrency64", 64, 10.0, 1000.0),
            (root / "custom_dir_concurrency128", 128, 20.0, 2000.0),
        ]
        for run_dir, conc, req_tp, tok_tp in dirs:
            run_dir.mkdir(parents=True)
            payload = {
                "input_config": make_config(conc),
                "request_throughput": {"avg": req_tp},
                "output_token_throughput": {"avg": tok_tp},
            }
            (run_dir / "profile_export_aiperf.json").write_text(json.dumps(payload))

        results = gates.extract_stress_test_metrics(artifacts_dir=str(root))
        assert list(results.keys()) == ["Qwen3-0.6B"]
        assert results["Qwen3-0.6B"]["concurrency"] == 128
        assert results["Qwen3-0.6B"]["throughput"] == 2000.0

    assert gates.aiperf_export_concurrency({}) == 0


def test_multinode_request_counts_exclude_warmup_phase(
    gates: SimpleNamespace, minimax_workload, tmp_path: Path
) -> None:
    workload = replace(
        minimax_workload, request_count=2, min_cancelled_requests=0, min_successful_requests=2
    )
    lines = [
        json.dumps({"metadata": {"benchmark_phase": "warmup"}, "metrics": {}}),
        json.dumps({"metadata": {"benchmark_phase": "profiling"}, "metrics": {}}),
        json.dumps({"metadata": {"benchmark_phase": "profiling"}, "metrics": {}}),
    ]
    (tmp_path / "profile_export.jsonl").write_text("\n".join(lines) + "\n")
    assert gates._check_aiperf_request_counts(tmp_path, workload) == 2


def test_stress_and_disagg_aiperf_commands_set_request_count_and_dataset_entries(
    gates: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stress_cmd = gates.create_aiperf_command(
        "test-model",
        "/models/test-model",
        50000,
        512,
        "http://127.0.0.1:8000",
        artifact_dir=str(tmp_path / "aiperf"),
    )
    assert stress_cmd[stress_cmd.index("--request-count") + 1] == "50000"
    assert stress_cmd[stress_cmd.index("--num-dataset-entries") + 1] == "100"

    recorded_cmds: list[list[str]] = []
    recorded_expected: list[int | None] = []
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    proc = SimpleNamespace(process=Mock(), log_path=str(work_dir / "worker.log"))

    globals_dict = gates.run_disaggregated_aiperf.__globals__
    monkeypatch.setitem(
        globals_dict,
        "setup_disagg_cluster",
        lambda *a, **k: ({"hostname": "127.0.0.1"}, [proc], [proc], proc, 8000, str(work_dir)),
    )
    monkeypatch.setitem(globals_dict, "wait_for_server", lambda *a, **k: True)
    monkeypatch.setitem(
        globals_dict, "check_call", lambda cmd, **k: recorded_cmds.append(list(cmd))
    )
    monkeypatch.setitem(globals_dict, "scan_logs_for_fatal_errors", lambda *a, **k: {})
    monkeypatch.setitem(
        globals_dict,
        "enforce_aiperf_error_rate",
        lambda *a, **k: recorded_expected.append(k.get("expected_records")),
    )
    monkeypatch.setitem(globals_dict, "terminate", lambda *a, **k: None)
    monkeypatch.setitem(globals_dict, "archive_process_logs", lambda *a, **k: None)

    cases = [
        (4, 8, "8", "100", 8),
        (4, None, "10", "64", 10),
        (8, None, "16", "64", 16),
    ]
    for concurrency, request_count, exp_req, exp_entries, exp_gate in cases:
        recorded_cmds.clear()
        recorded_expected.clear()
        gates.run_disaggregated_aiperf(
            config_file=str(tmp_path / "config.yaml"),
            model_path="/models/test-model",
            concurrency=concurrency,
            request_count=request_count,
            env={},
            cwd=str(tmp_path),
        )
        assert len(recorded_cmds) == 1
        cmd = recorded_cmds[0]
        assert cmd[cmd.index("--request-count") + 1] == exp_req
        assert cmd[cmd.index("--num-dataset-entries") + 1] == exp_entries
        assert recorded_expected == [exp_gate]
