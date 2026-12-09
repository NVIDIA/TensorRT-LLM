# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for post-stress log, request and acceptance gates."""

import ast
import json
import logging
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from test_common.error_utils import is_benign_line

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def gates() -> SimpleNamespace:
    # Execute the actual helpers without importing GPU-dependent integration fixtures.
    definitions = Path(__file__).resolve().parents[2] / "integration" / "defs"
    namespace = {
        "os": os,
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
    }
    sources = {
        "disaggregated/test_disaggregated.py": {
            "_FATAL_LOG_PATTERNS",
            "scan_logs_for_fatal_errors",
            "print_first_fatal_log_context",
        },
        "stress_test/disaggregated/test_multinode.py": {
            "_check_aiperf_request_counts",
            "_check_accuracy",
        },
    }
    for relative_path, names in sources.items():
        path = definitions / relative_path
        nodes = []
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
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


@pytest.mark.parametrize(
    ("cancelled", "successful", "errors", "failure"),
    [
        (5000, 45000, 0, None),
        (9999, 40000, 1, None),
        (49999, 1, 0, "1 successful requests"),
        (10000, 39999, 1, "39999 successful requests"),
        (2499, 47501, 0, "2499 cancelled requests"),
    ],
)
def test_request_coverage(
    gates: SimpleNamespace,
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
        gates._check_aiperf_request_counts(tmp_path, 2500, 40000)
    else:
        with pytest.raises(AssertionError, match=failure):
            gates._check_aiperf_request_counts(tmp_path, 2500, 40000)


def test_metadata_cancellations_are_not_successes(gates: SimpleNamespace, tmp_path: Path) -> None:
    record = {"metrics": {}, "metadata": {"was_cancelled": True}}
    (tmp_path / "profile_export.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(AssertionError, match="0 successful requests"):
        gates._check_aiperf_request_counts(tmp_path, 1, 1)


@pytest.mark.parametrize(
    ("average", "minimum", "expected", "failure"),
    [
        (None, 1.7, None, "Missing speculative counters without non-speculative"),
        (1, 1.7, 1.75, None),
        (1, 1.8, None, "Acceptance length 1.750 < 1.8"),
        (None, None, None, None),
    ],
    ids=["unexplained-missing", "weighted-pass", "weighted-fail", "disabled"],
)
def test_accuracy_acceptance_gate(
    gates: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    average: int | None,
    minimum: float | None,
    expected: float | None,
    failure: str | None,
) -> None:
    def create_completion(*, prompt: str, **kwargs: object) -> SimpleNamespace:
        speculative = prompt == "spec"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    text="answer",
                    finish_reason="stop",
                    speculative_decoding={"num_spec_steps": 2, "total_accepted_draft_tokens": 6}
                    if speculative and minimum is not None
                    else None,
                    avg_decoded_tokens_per_iter=average,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=len(prompt), completion_tokens=8 if speculative else 6
            ),
        )

    client = Mock(completions=SimpleNamespace(create=create_completion))
    openai = Mock()
    openai.return_value.__enter__ = Mock(return_value=client)
    openai.return_value.__exit__ = Mock(return_value=False)
    tokenizer = SimpleNamespace(encode=lambda prompt, **kwargs: list(prompt))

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

    for name, attributes in {
        "openai": {"OpenAI": openai},
        "defs.accuracy.accuracy_core": {
            "GSM8K": Mock(return_value=task),
            "HypothesisTestingParams": Mock(
                return_value=SimpleNamespace(threshold=90.0, report=Mock(), assert_passing=Mock())
            ),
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
                threshold=90.0,
                scores_filter=None,
                min_acceptance_length=minimum,
            ),
        ),
    )
    if failure is not None:
        with pytest.raises(AssertionError, match=failure):
            gates._check_accuracy(cluster, "http://unused")
        assert not (tmp_path / "accuracy.json").exists()
    else:
        gates._check_accuracy(cluster, "http://unused")
        summary = json.loads((tmp_path / "accuracy.json").read_text())
        assert summary["score"] == 95.0
        if minimum is None:
            assert "acceptance_length" not in summary
        else:
            # (2 speculative steps + 6 accepted tokens + 6 plain tokens) / (2 + 6).
            assert summary["acceptance_length"] == pytest.approx(expected)
            assert summary["acceptance_request_count"] == 2
            assert summary["non_speculative_request_count"] == 1
