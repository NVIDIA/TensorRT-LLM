# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the standalone attention comparison without CUDA or model weights."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
_SCRIPT = Path(__file__).resolve().parents[1] / "compare_attention.py"


def _run(tmp_path: Path, model: str, data: dict) -> list[dict]:
    breakdown = tmp_path / "breakdown.json"
    breakdown.write_text(
        json.dumps(
            {
                "model": model,
                "world_size": 1,
                "tokens_per_decode_step": 1,
                "cases": {
                    "context": {"phase": "prefill"},
                    "generation": {
                        "phase": "decode",
                        "batch_size": 8,
                        "kv_len": 8191,
                        "layers": [
                            {"layer": 0, "segments_ms": {"attn": 0.25}},
                            {"layer": 1, "ms": 10},
                        ],
                    },
                },
            }
        )
    )
    results = tmp_path / "results.json"
    results.write_text(json.dumps(data))
    output = subprocess.check_output(
        [sys.executable, _SCRIPT, breakdown, results, "--gpu", "NVIDIA GB300"], text=True
    )
    return list(csv.DictReader(output.splitlines()))


def test_forest_truncated_shape_and_unknown_hash(tmp_path: Path) -> None:
    target = "kimi_k31_pro_mxfp4__sm_10x__default"
    prefix = f"attention__v2_faked__{target}__ws1__tok8__"
    rows = [
        {
            "test_name": f"{prefix}{digest}__time",
            "shape": '{"batch_size":8,"head_dim"_123456',
            "phase": "generation",
            "primary_metric": "gpu_time_median_ms",
            "gpu": "NVIDIA GB300",
            "sparkline_values": [0.3, 0.2],
            "sparkline_versions": ["a", "b"],
        }
        for digest in ("923318109f90", "82d1d3ffea09", "unknown")
    ]
    first, second, unknown = _run(tmp_path, target, {"rows": rows})
    assert {first["pattern"], second["pattern"]} == {"balanced", "hotspot"}
    assert first["issues"] == second["issues"] == ""
    assert first["module_kv_len"] == "8191"
    assert unknown["module_ms"] == "0.2"
    assert unknown["attn_ms"] == "0.25"
    assert "unknown_candidate" in unknown["issues"] and "missing_kv_len" in unknown["issues"]


def test_raw_mismatch_and_skipped_score(tmp_path: Path) -> None:
    config = {
        "module": "attention",
        "impl": "v2_module",
        "phase": "generation",
        "model": "flash_nvfp4__sm_103__dep",
        "batch_size": 32,
        "num_cached_tokens": 4095,
    }
    rows = [
        {"requested_config": config, "latency_ms": {"score": 0.1}, "status": status}
        for status in ("success", "skipped")
    ]
    measured, skipped = _run(tmp_path, "DeepSeek-V4.1-Flash-FP8", {"results": rows})
    assert measured["module_ms"] == "0.1"
    assert {
        "quant_mismatch",
        "batch_size_mismatch",
        "kv_len_mismatch",
        "layer_mismatch",
        "missing_target",
        "missing_gpu",
    } <= set(measured["issues"].split(";"))
    assert skipped["module_ms"] == "" and "status:skipped" in skipped["issues"]
    assert skipped["attn_ms"] == "0.25"


def test_no_module_preserves_probe(tmp_path: Path) -> None:
    (row,) = _run(tmp_path, "GLM-5.3-Flash", {"rows": []})
    assert "no_module" in row["issues"]
    assert row["attn_ms"] == "0.25"
