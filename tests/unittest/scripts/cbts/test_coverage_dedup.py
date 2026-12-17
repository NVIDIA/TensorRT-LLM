# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for GPU changed-function dedup and representative preservation."""

from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage
from cbts.coverage.selection.dedup import deduplicate_gpu_entries, read_waives
from cbts.coverage.selection.touch_db import db_key, stage_family

pytestmark = pytest.mark.cpu_only
_FILE = "tensorrt_llm/example.py"
_MODEL = ("tensorrt_llm/_torch/models/modeling_example.py", "ExampleForCausalLM")


def test_projection_uses_exact_sets_and_pins_one_trusted_representative() -> None:
    a, b, both, unknown, untrusted, rule, empty = [
        f"test_x.py::test_{name}"
        for name in ("a", "b", "both", "unknown", "untrusted", "rule", "empty")
    ]
    name = "H100-4_GPUs-PyTorch-1"
    family = stage_family(name)
    stages = {name: Stage(name, "gpu", "x86", 1, 2)}
    projection = {
        (_FILE, "first"): {f"{name}/{test}" for test in [a, b, both, untrusted, rule]},
        (_FILE, "second"): {f"{name}/{both}"},
    }
    index = SimpleNamespace(
        blocks=[Block("gpu", 0, {}, [b, a, both, unknown, untrusted, rule, empty])]
    )
    removed, result = deduplicate_gpu_entries(
        projection,
        stages,
        index,
        {("gpu", 0): {a, b, both, unknown, untrusted, empty}},
        {f"{family}/{untrusted}"},
        models={
            (family, entry): frozenset({_MODEL}) for entry in [a, b, both, unknown, untrusted, rule]
        },
    )
    assert removed == {("gpu", 0): {b}}
    assert result["removed_cases"] == 1
    assert result["groups"] == [
        {
            "family": family,
            "models": [f"{_MODEL[0]}::{_MODEL[1]}"],
            "functions": [f"{_FILE}::first"],
            "group_size": 2,
            "representatives": [a],
            "removed": [b],
        }
    ]


@pytest.mark.parametrize(
    "other",
    [
        "CPU-Generic-x86-1",
        "H100-4_GPUs-PyTorch-1",
        "GB200-8_GPUs-2_Nodes-PyTorch-1",
        "A10-PackageSanityCheck-PY312-UB2404",
    ],
)
def test_shared_block_requires_a_supported_signature_in_every_family(other: str) -> None:
    name = "H100-PyTorch-1"
    a, b = "test_x.py::test_a", "test_x.py::test_b"
    stages = {n: Stage(n, "shared", "x86", 1, 1) for n in [name, other]}
    projection = {(_FILE, "load"): {f"{name}/{a}", f"{name}/{b}"}}
    # Missing coverage in the other family must never be treated as an empty duplicate.
    if other.startswith(("CPU-", "GB200-", "A10-")):
        projection[(_FILE, "load")].update({f"{other}/{a}", f"{other}/{b}"})
    removed, result = deduplicate_gpu_entries(
        projection,
        stages,
        SimpleNamespace(blocks=[Block("shared", 0, {}, [a, b])]),
        {("shared", 0): {a, b}},
        set(),
        models={(stage_family(n), entry): frozenset({_MODEL}) for n in stages for entry in [a, b]},
    )
    assert removed == {}
    assert result["removed_cases"] == 0
    assert result["unknown_model_entries"] == 0


def test_shards_union_and_cross_block_representatives_survive() -> None:
    a, b = "test_x.py::test_a", "test_x.py::test_b"
    names = ["H100-PyTorch-1", "H100-PyTorch-2"]
    stages = {n: Stage(n, "gpu", "x86", i + 1, 2) for i, n in enumerate(names)}
    projection = {(_FILE, "load"): {f"{names[0]}/{a}", f"{names[1]}/{b}"}}
    blocks = [Block("gpu", 0, {}, [b]), Block("gpu", 1, {}, [a])]
    removed, result = deduplicate_gpu_entries(
        projection,
        stages,
        SimpleNamespace(blocks=blocks),
        {("gpu", 0): {b}, ("gpu", 1): {a}},
        set(),
        models={("H100-PyTorch", entry): frozenset({_MODEL}) for entry in [a, b]},
    )
    assert removed == {("gpu", 0): {b}}
    assert result["groups"][0]["representatives"] == [a]


def test_shared_representatives_are_pinned_before_any_removal() -> None:
    a, b = "test_x.py::test_a", "test_x.py::test_b"
    stages = {n: Stage(n, "shared", "x86", 1, 1) for n in ["H100-PyTorch-1", "B200-PyTorch-1"]}
    projection = {
        (_FILE, "first"): {f"{n}/{test}" for n in stages for test in [a, b]},
        (_FILE, "second"): {f"B200-PyTorch-1/{b}"},
    }
    removed, result = deduplicate_gpu_entries(
        projection,
        stages,
        SimpleNamespace(blocks=[Block("shared", 0, {}, [a, b])]),
        {("shared", 0): {a, b}},
        set(),
        models={(stage_family(n), entry): frozenset({_MODEL}) for n in stages for entry in [a, b]},
    )
    # A is H100's representative; B has a unique signature on B200.
    assert removed == {}
    assert result["removed_cases"] == 0


@pytest.mark.parametrize(("size", "kept"), [(1, 1), (2, 1), (7, 4), (10, 5)])
def test_half_of_each_group_rounds_up_with_a_one_entry_floor(size: int, kept: int) -> None:
    entries = [f"test_x.py::test_{i:02d}" for i in range(size)]
    name = "H100-PyTorch-1"
    projection = {(_FILE, "load"): {f"{name}/{entry}" for entry in entries}}
    removed, result = deduplicate_gpu_entries(
        projection,
        {name: Stage(name, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=[Block("gpu", 0, {}, list(reversed(entries)))]),
        {("gpu", 0): set(entries)},
        set(),
        models={("H100-PyTorch", entry): frozenset({_MODEL}) for entry in entries},
    )
    assert result["keep_ratio"] == 0.5
    assert result["removed_cases"] == size - kept
    assert removed.get(("gpu", 0), set()) == set(entries[kept:])


def _select_group(entries: list[str], waived: set[str]) -> list[str]:
    """Return the representatives of one group with a shared model and projection."""
    name = "H100-1"
    _, result = deduplicate_gpu_entries(
        {(_FILE, "load"): {f"{name}/{db_key(entry)}" for entry in entries}},
        {name: Stage(name, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=[Block("gpu", 0, {}, entries)]),
        {("gpu", 0): set(entries)},
        set(),
        models={("H100", db_key(entry)): frozenset({_MODEL}) for entry in entries},
        waive_ids=waived,
    )
    (group,) = result["groups"]
    assert group["group_size"] == len(entries)
    assert result["removed_cases"] == len(group["removed"])
    assert set(group["removed"]) == set(entries) - waived - set(group["representatives"])
    return group["representatives"]


def test_pick_distinct_functions_before_more_parameters() -> None:
    entries = [
        f"test_x.py::test_{function}[{param}]"
        for function in ("logits", "logprobs")
        for param in ("False", "True")
    ]
    assert _select_group(entries[::-1], set()) == [entries[0], entries[3]]
    assert _select_group(entries, {entries[0]}) == [entries[1], entries[3]]


def test_function_identity_keeps_file_and_class_and_ignores_parameter_syntax() -> None:
    entries = [
        "a.py::TestA::test_run[input[0]] TIMEOUT (90)",
        "a.py::TestA::test_run[other] ISOLATION",
        "a.py::TestB::test_run[x]",
        "a.py::TestB::test_run[y]",
        "b.py::TestA::test_run[x]",
        "b.py::TestA::test_run[y]",
    ]
    assert _select_group(entries, set()) == [entries[0], entries[3], entries[4]]


def test_waiving_a_duplicate_does_not_reduce_the_quota() -> None:
    entries = [f"x.py::test_a[{i}]" for i in range(3)] + ["x.py::test_b[0]", "x.py::test_b[1]"]
    expected = [entries[0], entries[4], entries[1]]
    assert _select_group(entries, set()) == expected
    assert _select_group(entries, {entries[2]}) == expected


def test_different_and_composite_models_have_independent_quotas() -> None:
    entries = [f"test_x.py::test_{letter}" for letter in "abcdefg"]
    name, family = "H100-PyTorch-1", "H100-PyTorch"
    other = ("tensorrt_llm/_torch/models/modeling_other.py", "OtherForCausalLM")
    vision = ("tensorrt_llm/_torch/models/modeling_vision.py", "VisionModel")
    models = {
        (family, entry): model_set
        for entry, model_set in zip(
            entries[:6],
            [
                frozenset({_MODEL}),
                frozenset({_MODEL}),
                frozenset({other}),
                frozenset({other}),
                frozenset({_MODEL, vision}),
                frozenset({_MODEL, vision}),
            ],
        )
    }
    removed, result = deduplicate_gpu_entries(
        {(_FILE, "load"): {f"{name}/{entry}" for entry in entries}},
        {name: Stage(name, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=[Block("gpu", 0, {}, entries)]),
        {("gpu", 0): set(entries)},
        set(),
        models=models,
    )
    assert removed == {("gpu", 0): {entries[1], entries[3], entries[5]}}
    assert result["unknown_model_entries"] == 1  # g cannot be assigned to another model.
    assert sorted(group["group_size"] for group in result["groups"]) == [2, 2, 2]
    assert len({tuple(group["models"]) for group in result["groups"]}) == 3


def test_shared_block_requires_models_in_every_served_family() -> None:
    a, b = "test_x.py::test_a", "test_x.py::test_b"
    names = ["H100-PyTorch-1", "B200-PyTorch-1"]
    stages = {name: Stage(name, "shared", "x86", 1, 1) for name in names}
    removed, result = deduplicate_gpu_entries(
        {(_FILE, "load"): {f"{name}/{entry}" for name in names for entry in [a, b]}},
        stages,
        SimpleNamespace(blocks=[Block("shared", 0, {}, [a, b])]),
        {("shared", 0): {a, b}},
        set(),
        models={("H100-PyTorch", entry): frozenset({_MODEL}) for entry in [a, b]},
    )
    assert removed == {}
    assert result["unknown_model_entries"] == 2


@pytest.mark.parametrize(
    ("entry", "waive"),
    [
        ("a.py::test_a", "a.py::test_a"),
        ("a.py::test_a[param]", "full:H100/a.py::test_a"),
        ("unittest/pkg/ -m gpu", "unittest/pkg/a.py::test_one"),
        ("a.py::test_a SKIP (bug)", "other.py"),
    ],
)
def test_waived_entry_cannot_represent_or_replace_a_sibling(
    tmp_path: Path, entry: str, waive: str
) -> None:
    path = tmp_path / "tests/integration/test_lists/waives.txt"
    path.parent.mkdir(parents=True)
    path.write_text(f"{waive} SKIP (bug)\n# z.py::test_z SKIP (comment)\n")
    ids, sources = read_waives(tmp_path, None)
    assert sources == ["checkout"]
    name = "H100-1"
    entries = [entry, "z.py::test_z"]
    removed, result = deduplicate_gpu_entries(
        {(_FILE, "load"): {f"{name}/{db_key(e)}" for e in entries}},
        {name: Stage(name, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=[Block("gpu", 0, {}, entries)]),
        {("gpu", 0): set(entries)},
        set(),
        models={("H100", db_key(e)): frozenset({_MODEL}) for e in entries},
        waive_ids=ids,
    )
    assert not removed
    assert result["waived_entries"] == 1
    assert result["unknown_model_entries"] == 0


def test_distinct_runtime_conditions_cannot_share_a_representative() -> None:
    name = "H100-1"
    entries = ["a.py", "b.py"]
    blocks = [
        Block("gpu", i, {"wildcards": {"linux_distribution_name": [f"ubuntu{v}*"]}}, [entries[i]])
        for i, v in enumerate([22, 24])
    ]
    removed, result = deduplicate_gpu_entries(
        {(_FILE, "load"): {f"{name}/{e}" for e in entries}},
        {name: Stage(name, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=blocks),
        {("gpu", i): {entry} for i, entry in enumerate(entries)},
        set(),
        models={("H100", e): frozenset({_MODEL}) for e in entries},
    )
    assert not removed
    assert result["unknown_model_entries"] == 0
