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
"""Protect each machine's record and lists when two runs use the same directory."""

import pytest
from framework import SelectionHarness
from mocks import DeviceCases


@pytest.mark.parametrize(
    "first, second",
    [
        ((), ("--nodes=2",)),
        (("--nodes=2",), ()),
        (("--nodes=2",), ("--nodes=3",)),
        (("--ladder=4",), ("--gpus-per-node=4",)),
    ],
)
def test_reject_conflicting_topology(
    selection: SelectionHarness, first: tuple[str, ...], second: tuple[str, ...]
) -> None:
    """The same filenames can describe different allocations. Keep both original files intact."""
    options = ("--machine=GB200", "--selection-out-dir={out}")
    original = selection.run(DeviceCases.MODULE, *options, *first)
    assert original.written == ["GB200-4gpu.ids", "GB200.json"]
    before = {name: original.artifact(name).read_bytes() for name in original.written}
    (original.path / DeviceCases.IMPORT_SENTINEL).unlink()

    refused = selection.refuse(DeviceCases.MODULE, *options, *second)

    refused.result.stderr.fnmatch_lines(["*--selection-out-dir*GB200.json*different topology*"])
    assert not (refused.path / DeviceCases.IMPORT_SENTINEL).exists()
    assert {name: refused.artifact(name).read_bytes() for name in refused.written} == before


@pytest.mark.parametrize(
    "first, second",
    [
        ((), ("--nodes=1",)),
        (("--nodes=2",), ("--nodes=2", "--gpus-per-node=4")),
    ],
)
def test_reuse_matching_topology(
    selection: SelectionHarness, first: tuple[str, ...], second: tuple[str, ...]
) -> None:
    """The effective topology determines compatibility, including implicit defaults."""
    options = ("--machine=GB200", "--selection-out-dir={out}")
    original = selection.run(DeviceCases.MODULE, *options, *first)
    expected = original.record
    rerun = selection.run(DeviceCases.MODULE, *options, *second)
    assert rerun.record == expected
    assert rerun.ids(4) == original.selected


@pytest.mark.parametrize("content", ["{", "[]"])
def test_reject_unreadable_record(selection: SelectionHarness, content: str) -> None:
    """An invalid record cannot establish whether the existing list is safe to replace."""
    record = selection.seed("GB200.json", content)
    ids = selection.seed("GB200-4gpu.ids", "previous\n")

    refused = selection.refuse(
        DeviceCases.MODULE, "--machine=GB200", "--nodes=2", "--selection-out-dir={out}"
    )

    refused.result.stderr.fnmatch_lines(["*--selection-out-dir*GB200.json*"])
    assert record.read_text() == content
    assert ids.read_text() == "previous\n"
