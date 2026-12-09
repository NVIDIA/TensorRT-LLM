# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute two coordinates from your own completed AIPerf export, not a qualification or a result ledger."""

import argparse
import json
import math
from pathlib import Path


def required(test, message):
    if not test:
        raise ValueError(message)


def value(metrics, key, unit):
    x = metrics.get(key)
    if isinstance(x, dict):
        required(x.get("unit", unit) == unit, "Unexpected metric unit: " + key)
        x = x.get("value")
    required(type(x) in (int, float) and math.isfinite(x) and x > 0, "Invalid or missing " + key)
    if unit == "tokens":
        required(int(x) == x, "Non-integer token count.")
        return int(x)
    return x


def coordinates(meta, records, gpus):
    required(type(gpus) is int and gpus > 0, "Invalid physical GPU denominator.")
    m = meta["metadata"]
    required(
        m["scenario"] == "agentx" and m["submission_valid"] is True,
        "Export is not a valid AgentX submission.",
    )
    required(
        not meta.get("was_cancelled")
        and not meta.get("error_summary")
        and meta.get("error_request_count", {"avg": 0})["avg"] == 0,
        "Cancelled or failed requests.",
    )
    n = meta["request_count"]["avg"]
    required(type(n) in (int, float) and n > 0 and n == int(n), "Missing aggregate request count.")
    required(
        meta["input_config"]["endpoint"]["use_server_token_count"] is True
        and all(meta[k]["count"] == n for k in ("usage_prompt_tokens", "usage_completion_tokens")),
        "Missing server usage.",
    )
    count = total = 0
    start = end = None
    samples = []
    one = 0
    for row in records:
        required(not row.get("error"), "Request error.")
        h = row["metadata"]
        metrics = row["metrics"]
        if h.get("benchmark_phase") not in ("profiling", None):
            continue
        count += 1
        a, b = h["request_start_ns"], h["request_end_ns"]
        required(type(a) is type(b) is int and 0 < a < b, "Invalid profiling timestamps.")
        start = a if start is None else min(a, start)
        end = b if end is None else max(b, end)
        ni = value(metrics, "input_sequence_length", "tokens")
        no = value(metrics, "output_sequence_length", "tokens")
        required(
            ni == value(metrics, "usage_prompt_tokens", "tokens")
            and no == value(metrics, "usage_completion_tokens", "tokens"),
            "Record and server usage counts differ.",
        )
        total += ni + no
        diff = metrics.get("osl_mismatch_diff_pct")
        diff = diff.get("value") if isinstance(diff, dict) else diff
        required(
            diff is None or type(diff) in (int, float) and diff == 0,
            "Trace output length mismatch (not an unflagged hour).",
        )
        full = metrics.get("full_response_inter_token_latency")
        scalar = full.get("value") if isinstance(full, dict) else full
        if scalar is None and no == 1:
            one += 1
            continue
        samples.append(value(metrics, "full_response_inter_token_latency", "ms"))
    required(count == n and samples, "Incomplete profile or no full-response intervals.")
    samples.sort()
    at = 0.90 * (len(samples) - 1)
    lo = math.floor(at)
    fraction = at - lo
    p90 = samples[lo] + fraction * (samples[math.ceil(at)] - samples[lo])
    span = (end - start) / 1e9
    return {
        "profiling_requests": count,
        "one_token_requests_without_itl": one,
        "profiling_span_s": span,
        "physical_serving_gpus": gpus,
        "full_response_itl_p90_ms": p90,
        "tokens_per_s_user_p90_interactivity": 1000 / p90,
        "total_tokens_per_s_per_gpu": total / span / gpus,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export_dir", type=Path)
    p.add_argument("--gpus", type=int, required=True)
    a = p.parse_args()
    meta = json.loads((a.export_dir / "profile_export_aiperf.json").read_bytes())
    with (a.export_dir / "profile_export.jsonl").open(encoding="utf-8") as f:
        print(
            json.dumps(
                coordinates(meta, (json.loads(line) for line in f if line.strip()), a.gpus),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
