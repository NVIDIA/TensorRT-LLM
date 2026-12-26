# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for adapter-declared search expansion and pruning."""

from __future__ import annotations

import pytest
from moduleperf.runner.search import expand_case, parse_search_spec
from moduleperf.specs import CaseSpec

pytestmark = pytest.mark.cpu_only


def _case(search="none", max_configs=None):
    config = {
        "backend": "BASE",
        "comm_method": "AUTO",
        "search": search,
    }
    if max_configs is not None:
        config["max_configs"] = max_configs
    return CaseSpec(
        case_id="moe__search_unit__moe__time",
        module="moe",
        impl="v2_module",
        model="unit",
        recipe="unit_recipe",
        world_size=1,
        phase="moe",
        workload={"num_tokens": 8},
        config=config,
        timing={"mode": "eager", "warmup": 1, "iters": 2},
        provenance={},
    )


class AxisAdapter:
    name = "axis_fake"

    def search_axes(self, case):
        return {
            "backend": ["A", "B"],
            "comm_method": ["X", "Y"],
        }

    def prune_candidate(self, run):
        config = run.requested_config
        if config.get("backend") == "B" and config.get("comm_method") == "X":
            return "unit_prune:B_with_X"
        return None

    def expand(self, case):
        return expand_case(case, adapter=self)


class NoPruneAxisAdapter(AxisAdapter):
    def prune_candidate(self, run):
        return None


def test_parse_search_spec_forms():
    assert parse_search_spec(None) == ()
    assert parse_search_spec("none") == ()
    assert parse_search_spec("backend,comm") == ("backend", "comm")
    assert parse_search_spec("full") == ("full",)
    with pytest.raises(ValueError, match="duplicate axes"):
        parse_search_spec("backend,backend")


def test_search_none_expands_to_exactly_one_candidate():
    runs = expand_case(_case(search="none"), adapter=AxisAdapter())
    assert len(runs) == 1
    assert runs[0].prune_reason is None
    assert runs[0].candidate_id.endswith("__time")


def test_axis_expansion_is_cartesian_and_prune_rows_are_preserved():
    case = _case(search="backend,comm")
    runs = expand_case(case, adapter=AxisAdapter())
    assert len(runs) == 4
    pruned = [run for run in runs if run.prune_reason]
    planned = [run for run in runs if not run.prune_reason]
    assert len(pruned) == 1
    assert pruned[0].prune_reason == "unit_prune:B_with_X"
    assert len(planned) == 3
    assert len({run.candidate_id for run in runs}) == 4


def test_full_selects_all_declared_axes_deterministically():
    runs = expand_case(_case(search="full"), adapter=NoPruneAxisAdapter())
    assert len(runs) == 4
    first_axis_values = [
        (
            run.requested_config["backend"],
            run.requested_config["comm_method"],
        )
        for run in runs
    ]
    assert first_axis_values == [("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y")]


def test_adapter_axis_passes_parsing_and_undeclared_axis_is_pruned():
    assert parse_search_spec("nonexistent_axis") == ("nonexistent_axis",)
    runs = expand_case(_case(search="nonexistent_axis"), adapter=AxisAdapter())
    assert len(runs) == 1
    assert runs[0].prune_reason == "search_axis_not_declared:nonexistent_axis"
    with pytest.raises(ValueError, match="identifiers"):
        parse_search_spec("bad-axis")


def test_max_configs_truncates_valid_candidates_into_prune_rows():
    runs = expand_case(_case(search="backend", max_configs=1), adapter=NoPruneAxisAdapter())
    assert len(runs) == 2
    assert runs[0].prune_reason is None
    assert runs[1].prune_reason == "truncated_by_max_configs:1"


def test_prune_hook_exception_is_recorded_not_dropped():
    class BadHookAdapter(AxisAdapter):
        def prune_candidate(self, run):
            raise RuntimeError("boom")

    runs = expand_case(_case(search="none"), adapter=BadHookAdapter())
    assert len(runs) == 1
    assert runs[0].prune_reason.startswith("prune_hook_error:RuntimeError:boom")
