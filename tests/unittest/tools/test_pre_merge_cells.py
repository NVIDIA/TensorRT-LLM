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
"""CPU regressions for pre-merge selection and stale parameter cells."""

import pytest
from test_common import pre_merge_cells

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _configure_nested_pytest(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only load the collection hook under test in the miniature test suites.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makeini("[pytest]\nmarkers = post_merge")


def test_marks_match_the_grid_before_deselection(pytester: pytest.Pytester) -> None:
    suite = pytester.makepyfile("""
        import pytest

        PRE_MERGE_CELLS = {
            "test_grid": [{"x": None}, {"y": 1}, {"x": None, "y": 1}],
            "test_predicate": lambda params: params["x"] == 2,
        }

        @pytest.mark.parametrize("x,y", [(None, 1), (None, 2), (4, 3)],
                                 ids=["overlap", "partial", "remainder"])
        def test_grid(x, y, request):
            assert bool(request.node.get_closest_marker("post_merge")) == (x == 4)

        @pytest.mark.parametrize("x", [1, 2])
        def test_predicate(x, request):
            assert bool(request.node.get_closest_marker("post_merge")) == (x == 1)

        def test_unconfigured(request):
            assert request.node.get_closest_marker("post_merge") is None
    """)
    pytester.runpytest_inprocess("-q", plugins=[pre_merge_cells]).assert_outcomes(passed=6)
    pytester.runpytest_inprocess(
        "-q", "-m", "not post_merge", plugins=[pre_merge_cells]
    ).assert_outcomes(passed=4, deselected=2)
    pytester.runpytest_inprocess(
        "-q", "-m", "post_merge", f"{suite}::test_grid[remainder]", plugins=[pre_merge_cells]
    ).assert_outcomes(passed=1)


def test_reports_each_unmatched_function_and_cell(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("""
        import pytest

        PRE_MERGE_CELLS = {
            "test_old_name": [{"x": 1}],
            "test_grid": [{"x": 1}, {"x": 4}, {"old_param": None}],
            "test_predicate": lambda params: params["x"] == 4,
            "test_empty": [],
        }

        @pytest.mark.parametrize("x", [1, 2])
        def test_grid(x):
            pass

        @pytest.mark.parametrize("x", [1, 2])
        def test_predicate(x):
            pass

        @pytest.mark.parametrize("x", [1])
        def test_empty(x):
            pass
    """)
    pytester.makepyfile(test_empty_module='PRE_MERGE_CELLS = {"test_removed": [{"x": 1}]}')
    result = pytester.runpytest_inprocess("-q", "-m", "not post_merge", plugins=[pre_merge_cells])
    result.assert_outcomes(errors=2)
    output = result.stdout.str()
    assert "invalid PRE_MERGE_CELLS" in output
    assert "test_old_name: no parametrized test was collected" in output
    assert "test_removed: no parametrized test was collected" in output
    assert "test_grid: no collected case matches {'x': 4}" in output
    assert "test_grid: no collected case matches {'old_param': None}" in output
    assert "test_predicate: no collected case matches" in output
    assert "test_empty: no pre-merge cells configured" in output


def test_cells_can_span_test_classes(pytester: pytest.Pytester) -> None:
    suite = pytester.makepyfile("""
        import pytest

        PRE_MERGE_CELLS = {"test_grid": [{"x": 1}, {"x": 2}]}

        class TestFirst:
            @pytest.mark.parametrize("x", [1])
            def test_grid(self, x):
                pass

        class TestSecond:
            @pytest.mark.parametrize("x", [2])
            def test_grid(self, x):
                pass
    """)
    pytester.runpytest_inprocess("-q", plugins=[pre_merge_cells]).assert_outcomes(passed=2)
    pytester.runpytest_inprocess(
        "-q", f"{suite}::TestFirst::test_grid[1]", plugins=[pre_merge_cells]
    ).assert_outcomes(passed=1)


def test_last_failed_skips_uncollected_modules(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_retry="""
            from pathlib import Path
            import pytest

            PRE_MERGE_CELLS = {"test_case": [{"x": 1}, {"x": 2}]}

            @pytest.mark.parametrize("x", [1, 2])
            def test_case(x):
                assert x == 1 or Path("retry-ready").exists()
        """,
        test_sibling="""
            from pathlib import Path
            import pytest

            Path("sibling-imported").touch()
            PRE_MERGE_CELLS = {"test_grid": [{"x": 1}]}

            @pytest.mark.parametrize("x", [1, 2])
            def test_grid(x):
                pass
        """,
    )
    pytester.runpytest_inprocess("-q", plugins=[pre_merge_cells]).assert_outcomes(
        passed=3, failed=1
    )
    imported = pytester.path / "sibling-imported"
    imported.unlink()
    (pytester.path / "retry-ready").touch()
    pytester.runpytest_inprocess("-q", "--lf", plugins=[pre_merge_cells]).assert_outcomes(passed=1)
    assert not imported.exists()
