# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the aggregate AgentX result tables. This does not launch a benchmark."""

import csv
import json
import math
from collections import Counter
from pathlib import Path


class InvalidResults(ValueError):
    """The published aggregates are inconsistent."""


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise InvalidResults(message)


def _frontier(points: dict[int, tuple[float, float]]) -> list[int]:
    return sorted(
        i
        for i, (x, y) in points.items()
        if not any(a >= x and b >= y and (a > x or b > y) for a, b in points.values())
    )


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_deployments(root: Path, index: Path) -> None:
    """Match each measured point to its serving recipe, not just to a nearby concurrency."""
    recipes = json.loads(index.read_text(encoding="utf-8"))
    workloads = recipes["formal_workloads"]
    rows = _csv(root / "points.csv")
    matched = set()
    for row in rows:
        name = f"{row['deployment']}-c{row['client_concurrency']}"
        _check(name in workloads, f"missing workload: {name}")
        workload = workloads[name]
        match = (
            workload["deployment"] == row["deployment"]
            and workload["offered_concurrency"] == int(row["client_concurrency"])
            and workload["engine_max_batch_size"] == int(row["engine_max_batch_size"])
            and workload["serving_gpus"] == int(row["physical_gpus"])
            and workload["final_timed_seconds"] == int(row["requested_window_s"])
            and workload["acceptance"] == "proxy-2.32"
        )
        _check(match, f"deployment mismatch: {name}")
        yaml = recipes["configs"][workload["config"]]["file"]
        _check((index.parent / yaml).is_file(), f"missing service configuration: {name}")
        matched.add(name)
    _check(len(matched) == len(rows) and matched == set(workloads), "workload roster mismatch")


def verify(root: Path) -> tuple[int, list[int]]:
    """Validate the bundled numbers and return the number of hours and final frontier."""
    rows = _csv(root / "points.csv")
    points = {}
    for ordinal, row in enumerate(rows, 1):
        _check(int(row["point"]) == ordinal, "unexpected point order")
        gpus = int(row["physical_gpus"])
        span = float(row["span_s"])
        p90 = float(row["itl_p90_ms"])
        inputs, outputs = int(row["input_tokens"]), int(row["output_tokens"])
        _check(
            gpus > 0 and span > 0 and p90 > 0 and inputs > 0 and outputs > 0, "nonpositive input"
        )
        _check(int(row["requested_window_s"]) == 3600, "nonformal window")
        x, y = 1000.0 / p90, (inputs + outputs) / span / gpus
        for value, field in (
            (x, "x_tok_s_user"),
            (y, "y_total_tok_s_gpu"),
            (outputs / span / gpus, "generated_tok_s_gpu"),
        ):
            _check(
                math.isclose(value, float(row[field]), rel_tol=1e-12), f"point {ordinal}: {field}"
            )
        points[ordinal] = (x, y)
        expected = [int(item) for item in row["frontier_after"].split()]
        _check(_frontier(points) == expected, f"point {ordinal}: frontier disagrees")

    final = _frontier(points)
    flags = [int(r["point"]) for r in rows if r["on_final_frontier"] == "true"]
    _check(len(points) == 8 and flags == final == [1, 2, 4, 8], "unexpected final frontier")
    attempts = _csv(root / "attempts.csv")
    accepted = [row for row in attempts if row["formal_point"]]
    _check(len({row["attempt"] for row in attempts}) == len(attempts) == 155, "attempt IDs")
    _check(
        Counter(int(row["formal_point"]) for row in accepted) == Counter(points.keys()),
        "each hour must belong to exactly one attempt",
    )
    _check(all(row["lifecycle"] == "completed" for row in accepted), "incomplete formal attempt")
    suites = json.loads((root / "quality.json").read_text(encoding="utf-8"))["suites"]
    c180 = [r for r in suites if r["deployment"] == "tp1-host320-capped"]
    _check(
        {r["task"] for r in c180} == {"gsm8k", "gpqa", "mmmu"} and len(c180) == 3,
        "missing c180 quality status",
    )
    _check(
        all(
            r["correct"] is None and r["samples"] == 0 and r["status"] == "not measured"
            for r in c180
        ),
        "historical accuracy must not transfer to c180",
    )
    return len(rows), final


if __name__ == "__main__":
    example = Path(__file__).resolve().parent
    count, surviving = verify(example / "results")
    check_deployments(example / "results", example / "serving" / "index.json")
    print(f"{count} accepted 3600 s windows; final non-dominated points: {surviving}")
