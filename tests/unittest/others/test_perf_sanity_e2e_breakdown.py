# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The perf-sanity harness reads what the E2E breakdown tool prints, and its configs are valid.

The harness side is loaded from its real source without importing the serving stack: only its
E2E breakdown definitions are executed.
"""

import ast
import re
from pathlib import Path
from typing import Dict

import pytest
import yaml

from tensorrt_llm.tools.e2e_breakdown import report
from tensorrt_llm.tools.e2e_breakdown.cases import parse_cases

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[3]
_PERF_SANITY = _REPO / "tests" / "integration" / "defs" / "perf" / "test_perf_sanity.py"
_AGGR_CONFIGS = _REPO / "tests" / "scripts" / "perf-sanity" / "aggregated"
_NAMES = {
    "E2E_BREAKDOWN_METRIC_LOG_QUERY",
    "E2E_BREAKDOWN_REQUIRED_METRICS",
    "E2E_BREAKDOWN_REGRESSION_METRICS",
    "E2E_BREAKDOWN_UNCOMPARED_METRICS",
    "parse_e2e_breakdown_metrics",
    "BreakdownCaseConfig",
}


def _defined_name(node: ast.stmt):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        return target.id if isinstance(target, ast.Name) else None
    return None


@pytest.fixture(scope="module")
def harness() -> dict:
    """Execute only the harness's E2E breakdown definitions."""
    tree = ast.parse(_PERF_SANITY.read_text())
    nodes = [node for node in tree.body if _defined_name(node) in _NAMES]
    found = {_defined_name(node) for node in nodes}
    assert found == _NAMES, f"test_perf_sanity.py is missing {_NAMES - found}"
    namespace = {"re": re, "Dict": Dict}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_PERF_SANITY), "exec"), namespace)
    return namespace


def _breakdown_server_configs():
    """``(config file, server config)`` of every aggregated server config with breakdown_configs."""
    found = []
    for path in sorted(_AGGR_CONFIGS.glob("*.yaml")):
        config = yaml.safe_load(path.read_text())
        for server in config.get("server_configs") or []:
            if "breakdown_configs" in server:
                found.append((path.name, server))
    return found


def _tool_result():
    """A breakdown result as the tool reports it: two cases on two ranks."""
    cases = parse_cases(
        [
            {"name": "decode_b8_kv8k", "batch_size": 8, "input_len": 1, "kv_len": 8192},
            {"name": "prefill_b1_4k_on_4k", "batch_size": 1, "input_len": 4096, "kv_len": 4096},
        ]
    )
    segments = [
        {"name": "embed", "layer": None, "ms": [0.05]},
        {"name": "attn", "layer": 0, "ms": [1.5]},
        {"name": "moe", "layer": 0, "ms": [4.0]},
        {"name": "end", "layer": None, "ms": [0.1]},
    ]
    measured = {"forward_ms": [5.5], "probed_forward_ms": [5.65], "segments": segments}
    ranks = [
        {
            "rank": rank,
            "tokens_per_decode_step": 5,
            "layer_kinds": {0: "kda_moe"},
            "cases": {case.name: measured for case in cases},
        }
        for rank in range(2)
    ]
    return report.aggregate(cases, ranks)


def test_harness_reads_the_tool_metric_lines(harness):
    assert harness["E2E_BREAKDOWN_METRIC_LOG_QUERY"].pattern == report.METRIC_LINE.pattern
    result = _tool_result()
    log = "\n".join(
        ["[TRT-LLM] [I] building", report.format_table(result)] + report.metric_lines(result)
    )
    parsed = harness["parse_e2e_breakdown_metrics"](log)
    assert parsed == report.parse_metric_lines(log)
    assert list(parsed) == ["decode_b8_kv8k", "prefill_b1_4k_on_4k"]
    for metrics in parsed.values():
        assert set(harness["E2E_BREAKDOWN_REQUIRED_METRICS"]) <= set(metrics)
        assert metrics["forward"] == pytest.approx(5.5)
        assert metrics["layers_moe"] == pytest.approx(4.0)
        assert metrics["kda_moe_moe"] == pytest.approx(4.0)


def test_regression_metrics_are_reported_metrics(harness):
    reported = {
        f"d_eb_{name}" for name in report.summary_metrics(_tool_result()["cases"]["decode_b8_kv8k"])
    }
    # Only the unprobed forward gates a build; the probe overhead is uploaded and never compared.
    assert harness["E2E_BREAKDOWN_REGRESSION_METRICS"] == ["d_eb_forward"]
    assert tuple(harness["E2E_BREAKDOWN_UNCOMPARED_METRICS"]) == ("d_eb_probe_overhead",)
    assert set(harness["E2E_BREAKDOWN_REGRESSION_METRICS"]) <= reported
    assert set(harness["E2E_BREAKDOWN_UNCOMPARED_METRICS"]) <= reported


def test_breakdown_case_db_fields(harness):
    decode = harness["BreakdownCaseConfig"]({"name": "decode_b1", "batch_size": 1, "input_len": 1})
    assert decode.to_db_data() == {
        "s_breakdown_case": "decode_b1",
        "s_breakdown_phase": "decode",
        "l_breakdown_batch_size": 1,
        "l_breakdown_input_len": 1,
        "l_breakdown_kv_len": 0,
    }
    data = {"name": "prefill_b1_4k_on_4k", "batch_size": 1, "input_len": 4096, "kv_len": 4096}
    prefill = harness["BreakdownCaseConfig"](data)
    assert prefill.to_db_data()["s_breakdown_phase"] == "prefill"
    assert prefill.to_db_data()["l_breakdown_kv_len"] == 4096
    # The harness hands the tool the case as written.
    assert prefill.data == data


def test_breakdown_configs_are_valid():
    configs = _breakdown_server_configs()
    assert configs, f"no server config in {_AGGR_CONFIGS} has breakdown_configs"
    for file_name, server in configs:
        where = f"{file_name}: {server['name']}"
        assert "client_configs" not in server, f"{where}: a breakdown runs no clients"
        # The tool's own checks, so that a bad case fails here rather than on the GPUs.
        parse_cases(server["breakdown_configs"])
        assert server.get("modeling_v2") == "require", (
            f"{where}: the probes are in the modeling_v2 targets"
        )
