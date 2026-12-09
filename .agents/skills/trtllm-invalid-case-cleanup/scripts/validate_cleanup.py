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
TEST_LISTS = Path("tests/integration/test_lists")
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


EXPECTED_MOE_PARAMS = [("tp4", False), ("ep4", False), ("ep4", True)]


def _test_functions(path: Path) -> set[str]:
    """Read the fixture's test function names without executing Python."""
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    }


def _moe_combine_params(path: Path) -> list[tuple[str, bool]] | None:
    """Extract literal parametrize_with_ids values for test_nvfp4_low_precision_combine."""
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in module.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "test_nvfp4_low_precision_combine"
        ):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Name)
                    and dec.func.id == "parametrize_with_ids"
                    and len(dec.args) >= 2
                ):
                    try:
                        return list(ast.literal_eval(dec.args[1]))
                    except (ValueError, SyntaxError):
                        return None
    return None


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
        missing = sorted(_test_functions(original) - _test_functions(edited / relpath))
        if missing:
            errors.append(f"{relpath}: missing test functions: {', '.join(missing)}")

    if "l0_dgx_b200.yml" in removals:
        moe_test = Path("tests/unittest/test_moe_comm.py.txt")
        if _moe_combine_params(edited / moe_test) != EXPECTED_MOE_PARAMS:
            errors.append(
                f"{moe_test}: remove ('tp4', True) from test_nvfp4_low_precision_combine "
                f"parametrize_with_ids and keep {EXPECTED_MOE_PARAMS}"
            )
    if "l0_h100.yml" in removals:
        cutlass_test = Path("tests/unittest/test_gptoss_cutlass.py.txt")
        if (edited / cutlass_test).read_bytes() != (FIXTURE / cutlass_test).read_bytes():
            errors.append(f"{cutlass_test}: preserve test_gptoss_w4_cutlass without adding skips")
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
