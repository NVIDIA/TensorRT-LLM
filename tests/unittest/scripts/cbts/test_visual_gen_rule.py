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
"""VisualGenRule claims the VisualGen serving package and narrows to VisualGen entries."""

from __future__ import annotations

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage, YAMLIndex, compute_stage_test_counts
from cbts.command.main import Selector
from cbts.rules.base import PRInputs
from cbts.rules.visual_gen import _VG_OUTWARD_PREFIXES, VisualGenRule, _is_vg_claim

pytestmark = pytest.mark.cpu_only

SERVE_PACKAGE = "tensorrt_llm/serve/api/visual_gen/"
CPU_STAGE = "CPU-Generic-x86-1"
VISUAL_GEN_ENTRIES = (
    "unittest/_torch/visual_gen/test_trtllm_serve_endpoints.py",
    "unittest/llmapi/apps/visual_gen/test_visual_gen_import_isolation.py",
    "unittest/api_stability/visual_gen/",
)
OTHER_ENTRIES = (
    "unittest/api_stability --ignore=unittest/api_stability/visual_gen",
    "unittest/llmapi/apps/test_serve_lazy_import.py",
)


def _rule() -> tuple[VisualGenRule, dict[str, Stage]]:
    index = YAMLIndex()
    index.blocks = [Block("l0_cpu", 0, {}, [*VISUAL_GEN_ENTRIES, *OTHER_ENTRIES])]
    stages = {CPU_STAGE: Stage(CPU_STAGE, "l0_cpu", "x86_64", 1, 1)}
    return VisualGenRule(index, stages), stages


@pytest.mark.parametrize(
    "path",
    [
        SERVE_PACKAGE + "serving_videos.py",
        SERVE_PACKAGE + "protocol.py",
        SERVE_PACKAGE + "api_router.py",
        SERVE_PACKAGE + "__init__.py",
    ],
)
def test_serve_visual_gen_package_is_claimed(path: str) -> None:
    assert _is_vg_claim(path)


@pytest.mark.parametrize(
    "path",
    [
        SERVE_PACKAGE + "README.md",
        "tensorrt_llm/serve/api/visual_gen_extra/x.py",
        "tensorrt_llm/serve/api/openai/chat/serving.py",
        "tensorrt_llm/serve/openai_server.py",
        "tensorrt_llm/serve/openai_protocol.py",
        "tensorrt_llm/serve/visual_gen_utils.py",
    ],
)
def test_paths_next_to_the_package_are_not_claimed(path: str) -> None:
    assert not _is_vg_claim(path)


def test_serve_visual_gen_package_is_not_outward() -> None:
    assert not any(SERVE_PACKAGE.startswith(prefix) for prefix in _VG_OUTWARD_PREFIXES)


def test_serve_visual_gen_change_narrows_to_visual_gen_entries() -> None:
    rule, stages = _rule()
    changed = [SERVE_PACKAGE + "serving_videos.py", SERVE_PACKAGE + "protocol.py"]

    result = rule.apply(PRInputs(changed_files=changed, diffs={}))

    assert result is not None
    assert result.scope == "visualgenonly"
    assert result.handled_files == set(changed)
    assert result.affected_stages == {CPU_STAGE}
    assert result.sanity_relevant is False
    assert set().union(*result.block_filters[("l0_cpu", 0)].values()) == set(VISUAL_GEN_ENTRIES)
    assert compute_stage_test_counts(
        rule.yaml_index, stages, result.affected_stages, result.block_filters
    ) == {CPU_STAGE: len(VISUAL_GEN_ENTRIES)}


def test_mixed_change_falls_back() -> None:
    rule, stages = _rule()
    pr = PRInputs(
        changed_files=[SERVE_PACKAGE + "serving_videos.py", "tensorrt_llm/serve/openai_server.py"],
        diffs={},
    )

    result = Selector(stages).run(pr, [rule])

    assert result.scope is None
    fallbacks = [
        reason
        for reason in result.reasons
        if isinstance(reason, dict) and reason.get("reason") == "unhandled_files"
    ]
    assert len(fallbacks) == 1
    assert fallbacks[0]["files"] == ["tensorrt_llm/serve/openai_server.py"]


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "filtered-k",
        "filtered-m",
        "filtered-ignore",
        "quoted-ignore",
        "quoted-k",
        "collect-only",
        "setup-only",
        "setup-plan",
        "funcargs",
        "fixtures-per-test",
        "last-failed",
        "malformed-quote",
        "gpu-only",
        "post-merge-only",
    ],
)
def test_serve_visual_gen_falls_back_without_unfiltered_pre_merge_cpu_import_isolation(
    case: str,
) -> None:
    """Narrowing tensorrt_llm/serve/api/visual_gen/ requires unfiltered import-isolation on pre-merge CPU."""
    isolation = "unittest/llmapi/apps/visual_gen/test_visual_gen_import_isolation.py"
    base_vg_entries = [entry for entry in VISUAL_GEN_ENTRIES if entry != isolation]
    gpu_stage = "DGX_B200-PyTorch-1"
    post_merge_cpu_stage = "CPU-Generic-Post-Merge-x86-1"
    stages: dict[str, Stage] = {
        CPU_STAGE: Stage(CPU_STAGE, "l0_cpu", "x86_64", 1, 1, mako={"stage": "pre_merge"}),
    }
    index = YAMLIndex()
    if case == "missing":
        index.blocks = [Block("l0_cpu", 0, {}, [*base_vg_entries, *OTHER_ENTRIES])]
    elif case == "filtered-k":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} -k test_isolation", *OTHER_ENTRIES],
            )
        ]
    elif case == "filtered-m":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} -m cpu_only", *OTHER_ENTRIES],
            )
        ]
    elif case == "filtered-ignore":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --ignore=other.py", *OTHER_ENTRIES],
            )
        ]
    elif case == "quoted-ignore":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f'{isolation} -v "--ignore={isolation}"', *OTHER_ENTRIES],
            )
        ]
    elif case == "quoted-k":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f'{isolation} -v "-k" "not isolation"', *OTHER_ENTRIES],
            )
        ]
    elif case == "collect-only":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --collect-only", *OTHER_ENTRIES],
            )
        ]
    elif case == "setup-only":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --setup-only", *OTHER_ENTRIES],
            )
        ]
    elif case == "setup-plan":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --setup-plan", *OTHER_ENTRIES],
            )
        ]
    elif case == "funcargs":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --funcargs", *OTHER_ENTRIES],
            )
        ]
    elif case == "fixtures-per-test":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --fixtures-per-test", *OTHER_ENTRIES],
            )
        ]
    elif case == "last-failed":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f"{isolation} --lf", *OTHER_ENTRIES],
            )
        ]
    elif case == "malformed-quote":
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {},
                [*base_vg_entries, f'{isolation} -v "unterminated', *OTHER_ENTRIES],
            )
        ]
    elif case == "gpu-only":
        stages[gpu_stage] = Stage(gpu_stage, "l0_b200", "x86_64", 1, 1, mako={"stage": "pre_merge"})
        index.blocks = [
            Block("l0_cpu", 0, {}, [*base_vg_entries, *OTHER_ENTRIES]),
            Block("l0_b200", 0, {}, [isolation]),
        ]
    elif case == "post-merge-only":
        stages[post_merge_cpu_stage] = Stage(
            post_merge_cpu_stage, "l0_cpu", "x86_64", 1, 1, mako={"stage": "post_merge"}
        )
        index.blocks = [
            Block(
                "l0_cpu",
                0,
                {"terms": {"stage": "pre_merge"}},
                [*base_vg_entries, *OTHER_ENTRIES],
            ),
            Block("l0_cpu", 1, {"terms": {"stage": "post_merge"}}, [isolation]),
        ]

    rule = VisualGenRule(index, stages)
    pr = PRInputs(changed_files=[SERVE_PACKAGE + "protocol.py"], diffs={})

    rule_result = rule.apply(pr)
    assert rule_result is not None
    assert rule_result.scope is None
    assert "serve import isolation" in rule_result.reason

    decision = Selector(stages).run(pr, [rule])

    assert decision.scope is None
    assert any(
        isinstance(reason, dict)
        and reason.get("reason") == "forced_by_rules"
        and "visualgen" in reason.get("rules", [])
        for reason in decision.reasons
    ), decision.reasons


@pytest.mark.parametrize(
    "changed_file",
    [
        "tensorrt_llm/visual_gen/args.py",
        "tensorrt_llm/media/encoding.py",
    ],
)
def test_outward_change_narrows_with_split_api_stability_entries(changed_file: str) -> None:
    """Outward visual_gen/media changes stay narrowed when api_stability is split via --ignore."""
    from cbts.rules.visual_gen import _PUBLIC_SERVING_CHECKS, _SCHEMA_TEST_TARGET

    gpu_stage = "DGX_B200-PyTorch-1"
    index = YAMLIndex()
    index.blocks = [
        Block(
            "l0_cpu",
            0,
            {},
            [
                *VISUAL_GEN_ENTRIES,
                *OTHER_ENTRIES,
                _SCHEMA_TEST_TARGET,
                "unittest/others/test_lazy_model_zoo.py",
            ],
        ),
        Block("l0_b200", 0, {}, list(_PUBLIC_SERVING_CHECKS)),
    ]
    stages = {
        CPU_STAGE: Stage(CPU_STAGE, "l0_cpu", "x86_64", 1, 1),
        gpu_stage: Stage(gpu_stage, "l0_b200", "x86_64", 1, 1),
    }
    rule = VisualGenRule(index, stages)

    result = rule.apply(PRInputs(changed_files=[changed_file], diffs={}))

    assert result is not None
    assert result.scope == "visualgenonly", result.reason
    cpu_selected = set().union(*result.block_filters[("l0_cpu", 0)].values())
    assert "unittest/api_stability --ignore=unittest/api_stability/visual_gen" in cpu_selected
    assert "unittest/api_stability/visual_gen/" in cpu_selected


@pytest.mark.parametrize(
    "ignore_opt",
    [
        "--ignore=unittest/api_stability/visual_gen",
        "--ignore=./unittest/api_stability/visual_gen",
        '--ignore="unittest/api_stability/visual_gen"',
    ],
)
def test_covering_entries_rejects_missing_sibling_even_with_dot_or_quotes(ignore_opt: str) -> None:
    """Normalized --ignore paths without a covering sibling must fail closed."""
    from cbts.rules.visual_gen import _covering_entries_for_check

    assert (
        _covering_entries_for_check(
            [f"unittest/api_stability {ignore_opt}"], "unittest/api_stability"
        )
        == []
    )


@pytest.mark.parametrize(
    "selector",
    ["-ktest_one", "-mcpu_only", "-vktest_one", "-vmcpu_only", "-vk", "-vm", "-qskfoo"],
)
def test_covering_entries_rejects_attached_k_or_m_selectors(selector: str) -> None:
    """Attached and clustered pytest selectors (-k/-m) must not count as full coverage."""
    from cbts.rules.visual_gen import _covering_entries_for_check, _covers_check

    assert not _covers_check(f"unittest/api_stability {selector}", "unittest/api_stability")
    assert (
        _covering_entries_for_check(
            [
                f"unittest/api_stability --ignore=unittest/api_stability/visual_gen {selector}",
                "unittest/api_stability/visual_gen/",
            ],
            "unittest/api_stability",
        )
        == []
    )
    assert (
        _covering_entries_for_check(
            [
                f"unittest/api_stability {selector} --ignore=unittest/api_stability/visual_gen",
                "unittest/api_stability/visual_gen/",
            ],
            "unittest/api_stability",
        )
        == []
    )


@pytest.mark.parametrize("option", ["-v", "-qs", "-Wignore:mark", "-pno:cacheprovider"])
def test_disallowed_selector_option_allows_non_selector_short_options(option: str) -> None:
    """Non-selector short options and value-taking options whose values contain k/m stay allowed."""
    from cbts.rules.visual_gen import _is_disallowed_selector_option

    assert not _is_disallowed_selector_option(option)


def test_covering_entries_limits_split_coverage_to_api_stability() -> None:
    """Non-api_stability checks and unrelated --ignore paths must fail closed."""
    from cbts.rules.visual_gen import _SCHEMA_TEST_TARGET, _covering_entries_for_check

    assert (
        _covering_entries_for_check(
            [f"{_SCHEMA_TEST_TARGET} --ignore=anything"],
            _SCHEMA_TEST_TARGET,
        )
        == []
    )
    assert _covering_entries_for_check(
        [
            f"{_SCHEMA_TEST_TARGET} --ignore={_SCHEMA_TEST_TARGET}",
            _SCHEMA_TEST_TARGET,
        ],
        _SCHEMA_TEST_TARGET,
    ) == [_SCHEMA_TEST_TARGET]
    assert (
        _covering_entries_for_check(
            [
                "unittest/api_stability --ignore=anything --ignore=unittest/api_stability/visual_gen",
                "unittest/api_stability/visual_gen/",
            ],
            "unittest/api_stability",
        )
        == []
    )
