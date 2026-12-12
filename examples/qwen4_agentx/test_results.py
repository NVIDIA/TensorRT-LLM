# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests: python -I -m unittest discover -s examples/qwen4_agentx -p test_results.py."""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from verify_results import InvalidResults, _frontier, check_deployments, verify

RESULTS = Path(__file__).resolve().parent / "results"


class AggregateResultsTest(unittest.TestCase):
    def test_published_frontier(self):
        self.assertEqual(verify(RESULTS), (8, [1, 2, 4, 8]))

    def test_match_engine_batch_limit_separately_from_client_concurrency(self):
        source = RESULTS.parent / "serving" / "index.json"
        check_deployments(RESULTS, source)
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "index.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            data["formal_workloads"]["tp1-host320-capped-c180"]["engine_max_batch_size"] = 180
            shutil.copytree(
                source.parent / "configs" / "formal", index.parent / "configs" / "formal"
            )
            index.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(
                InvalidResults, "deployment mismatch: tp1-host320-capped-c180"
            ):
                check_deployments(RESULTS, index)

    def test_equal_points_do_not_dominate_each_other(self):
        values = {1: (10, 9), 2: (9, 11), 3: (9, 9), 4: (10, 9)}
        self.assertEqual(_frontier(values), [1, 2, 4])

    def test_reject_inconsistent_fields(self):
        fields = [("output_tokens", "3", "y_total_tok_s_gpu"), ("frontier_after", "2", "frontier")]
        for name, replacement, message in fields:
            with self.subTest(field=name), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "results"
                shutil.copytree(RESULTS, target)
                path = target / "points.csv"
                with path.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                rows[0][name] = replacement
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaisesRegex(InvalidResults, message):
                    verify(target)

    def test_unmeasured_is_not_zero_correct(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "results"
            shutil.copytree(RESULTS, target)
            path = target / "quality.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            next(s for s in data["suites"] if s["deployment"] == "tp1-host320-capped")[
                "correct"
            ] = 0
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(InvalidResults, "historical accuracy"):
                verify(target)
