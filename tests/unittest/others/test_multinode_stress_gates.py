# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for post-stress log and request-accounting gates."""

import ast
import json
import logging
import os
from collections import deque
from pathlib import Path
from types import SimpleNamespace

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
    }
    sources = {
        "disaggregated/test_disaggregated.py": {
            "_FATAL_LOG_PATTERNS",
            "scan_logs_for_fatal_errors",
            "print_first_fatal_log_context",
        },
        "stress_test/disaggregated/test_multinode.py": {"_check_aiperf_request_counts"},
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
