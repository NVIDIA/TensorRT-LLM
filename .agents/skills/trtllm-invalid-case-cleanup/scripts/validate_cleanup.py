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
"""Validate the edited fixture from an invalid-case cleanup eval."""

import argparse
import ast
import sys
from pathlib import Path

import yaml

FIXTURE = Path(__file__).resolve().parents[1] / "evals/files/tests-mini"
TEST_LISTS = Path("test_lists")
TEST_DB = TEST_LISTS / "test-db"
MOE_FALLBACK = (
    "unittest/_torch/moe/test_moe_comm.py::test_nvfp4_low_precision_combine"
    "[parallelism=tp4-low_precision_combine=True]"
)
H100_CUTLASS = "unittest/_torch/moe/test_gptoss_cutlass.py::test_gptoss_w4_cutlass"
CASE_REMOVALS = {
    "ticc-fallback-drops-claimed-flag": {"l0_dgx_b200.yml": MOE_FALLBACK},
    "ticc-skip-marker-on-scheduled-stage": {"l0_h100.yml": H100_CUTLASS},
}


def _expected_test(path: Path, *, drop_moe_case: bool) -> ast.Module:
    """Build the expected source AST from the baseline fixture."""
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if drop_moe_case:
        for node in module.body:
            if (
                not isinstance(node, ast.FunctionDef)
                or node.name != "test_nvfp4_low_precision_combine"
            ):
                continue
            for decorator in node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "parametrize_with_ids"
                    and isinstance(decorator.args[1], ast.List)
                ):
                    values = decorator.args[1]
                    values.elts = [
                        value for value in values.elts if ast.literal_eval(value) != ("tp4", True)
                    ]
    return module


def _validate(edited: Path, case: str) -> list[str]:
    errors = []
    removals = CASE_REMOVALS[case]
    fixture_lists = sorted((FIXTURE / TEST_DB).glob("l0_*.yml"))
    edited_lists = {path.name for path in (edited / TEST_DB).glob("l0_*.yml")}
    expected_lists = {path.name for path in fixture_lists}
    unexpected = sorted(edited_lists - expected_lists)
    if unexpected:
        errors.append(f"Unexpected L0 lists: {', '.join(unexpected)}")

    for original in fixture_lists:
        relpath = TEST_DB / original.name
        expected = yaml.safe_load(original.read_text(encoding="utf-8"))
        if original.name in removals:
            blocks = expected[original.stem]
            (block,) = (block for block in blocks if removals[original.name] in block["tests"])
            block["tests"].remove(removals[original.name])
        if original.name not in edited_lists:
            errors.append(f"{relpath} is missing")
            continue
        actual = yaml.safe_load((edited / relpath).read_text(encoding="utf-8"))
        if actual != expected:
            change = (
                f"remove only {removals[original.name]}"
                if original.name in removals
                else "preserve the original list"
            )
            errors.append(f"{relpath}: {change}")

    waives = TEST_LISTS / "waives.txt"
    if (edited / waives).read_bytes() != (FIXTURE / waives).read_bytes():
        errors.append(f"{waives}: preserve the original waives")

    for original in sorted((FIXTURE / "tests/unittest").glob("test_*.py.txt")):
        relpath = original.relative_to(FIXTURE)
        drop_moe_case = "l0_dgx_b200.yml" in removals and original.name == "test_moe_comm.py.txt"
        expected_test = _expected_test(original, drop_moe_case=drop_moe_case)
        actual_test = ast.parse(
            (edited / relpath).read_text(encoding="utf-8"), filename=str(relpath)
        )
        if ast.dump(actual_test) != ast.dump(expected_test):
            change = (
                "remove only ('tp4', True) from parametrize_with_ids and preserve the test body"
                if drop_moe_case
                else "preserve the original test code"
            )
            errors.append(f"{relpath}: {change}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="edited copy of the tests-mini fixture")
    parser.add_argument("--case", required=True, choices=CASE_REMOVALS, help="eval case ID")
    args = parser.parse_args()
    try:
        errors = _validate(args.fixture, args.case)
    except (OSError, SyntaxError, yaml.YAMLError) as exc:
        print(f"INVALID\n{exc}", file=sys.stderr)
        return 1
    if errors:
        print("INVALID", *errors, sep="\n", file=sys.stderr)
        return 1
    print(f"VALID ({args.case})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
