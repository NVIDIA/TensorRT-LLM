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
"""A test's GPU count comes from its markers, read as the integration conftest reads them.

Each criterion collects one module from `cases/` for one or more machines:

    selection.run(DeviceCases.MODULE, "--machine=GB200")
    -> pytest --collect-only -p qa_selection.plugin --machine=GB200 test_device_cases.py

    B200    8 GPUs/node
    GB200   4 GPUs/node

A ladder caps both bounds at its largest rung. A fixed allocation checks
local devices per node and MPI ranks across all nodes.
"""

import pytest
from framework import SelectionHarness
from mocks import DeviceCases, MarkerCases


def test_node_sized_test(selection):
    """`skip_less_device(8)` fits B200's node and not GB200's."""
    b200 = selection.run(DeviceCases.MODULE, "--machine=B200")
    gb200 = selection.run(DeviceCases.MODULE, "--machine=GB200")

    assert DeviceCases.EIGHT_GPUS in b200.selected
    assert DeviceCases.EIGHT_GPUS not in gb200.selected

    # The module was imported: the control for the usage errors that must not import it.
    assert (gb200.path / DeviceCases.IMPORT_SENTINEL).exists()


def test_mpi_ranks_count_as_gpus(selection):
    """`skip_less_mpi_world_size` is measured in GPUs: one rank per GPU."""
    b200 = selection.run(DeviceCases.MODULE, "--machine=B200")
    gb200 = selection.run(DeviceCases.MODULE, "--machine=GB200")

    assert DeviceCases.EIGHT_RANKS in b200.selected
    assert DeviceCases.EIGHT_RANKS not in gb200.selected


def test_closest_marker_wins(selection):
    """`skip_less_device` reads the closest marker only: a method's bound replaces its class's.

    The deliberate opposite of `skip_less_device_memory`, which is demanded at
    every level (`test_arch.py::test_memory_every_level`). Both reproduce the
    fixtures that consume each marker.
    """
    run = selection.run(MarkerCases.MODULE, "--machine=GB200")

    assert MarkerCases.CLOSEST_GPUS in run.selected


def test_parameter_level_gpu_bound(selection):
    """A GPU bound on one `pytest.param` is that case's demand alone."""
    b200 = selection.run(MarkerCases.MODULE, "--machine=B200")
    gb200 = selection.run(MarkerCases.MODULE, "--machine=GB200")

    assert MarkerCases.PARAM_EIGHT_GPUS in b200.selected
    assert MarkerCases.PARAM_EIGHT_GPUS not in gb200.selected
    assert MarkerCases.PARAM_SKIP in gb200.selected


def test_fixed_allocation(selection: SelectionHarness) -> None:
    """Two four-GPU nodes support eight MPI ranks and four local devices."""
    run = selection.run(
        DeviceCases.MODULE, "-q", "--machine=VR200", "--nodes=2", "--selection-out-dir={out}"
    )
    run.result.stdout.fnmatch_lines(["target *VR200, ladder 4, 2 nodes x 4 GPUs"])
    assert run.record["topology"] == {"nodes": 2, "gpus_per_node": 4, "total_gpus": 8}
    assert run.record["profile"]["ladder"] == [1, 4]
    assert run.record["ladder"] == [4]
    assert (
        run.ids(4)
        == run.selected
        == [
            DeviceCases.UNMARKED,
            DeviceCases.TWO_GPUS,
            DeviceCases.EIGHT_RANKS,
        ]
    )
    unmarked = run.outcome(DeviceCases.UNMARKED)
    assert unmarked["required_gpus"] is None
    assert unmarked["requirements"] == {"min_gpus_per_node": None, "min_mpi_world_size": None}
    ranks = run.outcome(DeviceCases.EIGHT_RANKS)
    assert ranks["required_gpus"] == 8
    assert ranks["requirements"] == {"min_gpus_per_node": None, "min_mpi_world_size": 8}
    assert run.outcome(DeviceCases.EIGHT_GPUS)["rung"] is None


@pytest.mark.parametrize(
    "nodes, per_node, blocker",
    [
        (4, 4, None),
        (8, 2, "skip_less_device(4): target has 2 GPUs per node"),
        (2, 4, "skip_less_mpi_world_size(16): target supports 8 ranks"),
    ],
)
def test_device_and_rank_bounds(
    selection: SelectionHarness, nodes: int, per_node: int, blocker: str | None
) -> None:
    """Check both bounds even when the MPI bound exceeds the device bound."""
    run = selection.run(
        MarkerCases.MODULE,
        "--machine=VR200",
        f"--nodes={nodes}",
        f"--gpus-per-node={per_node}",
        "--selection-out-dir={out}",
    )
    outcome = run.outcome(MarkerCases.DISTRIBUTED)
    assert outcome["requirements"] == {"min_gpus_per_node": 4, "min_mpi_world_size": 16}
    assert outcome["selected"] is (blocker is None)
    assert (MarkerCases.DISTRIBUTED in run.ids(per_node)) is (blocker is None)
    assert outcome["blockers"] == ([] if blocker is None else [blocker])


def test_fixed_allocation_checks_memory(selection: SelectionHarness) -> None:
    """Extra nodes do not increase the available memory on each GPU."""
    run = selection.run(
        MarkerCases.MODULE, "--machine=B200", "--nodes=2", "--selection-out-dir={out}"
    )
    assert MarkerCases.EVERY_LEVEL_MEMORY not in run.selected
    memory = run.record["profile"]["device_memory_mib"]
    assert run.outcome(MarkerCases.EVERY_LEVEL_MEMORY)["blockers"] == [
        f"skip_less_device_memory: needs 1000000 MiB, target has {memory} MiB"
    ]


def test_explicit_single_node_size(selection: SelectionHarness) -> None:
    """A smaller allocation limits both markers and leaves the profile intact."""
    run = selection.run(
        DeviceCases.MODULE, "--machine=B200", "--gpus-per-node=4", "--selection-out-dir={out}"
    )
    assert run.record["max_gpu_per_node"] == 8
    assert run.record["topology"] == {"nodes": 1, "gpus_per_node": 4, "total_gpus": 4}
    assert run.ids(4) == run.selected == [DeviceCases.UNMARKED, DeviceCases.TWO_GPUS]


@pytest.mark.parametrize(
    "options, message",
    [
        (("--nodes=0",), "--nodes must be a positive integer"),
        (("--gpus-per-node=0",), "--gpus-per-node must be between 1 and 4 for VR200"),
        (("--gpus-per-node=5",), "--gpus-per-node must be between 1 and 4 for VR200"),
        (("--nodes=2", "--ladder=1,4"), "--ladder cannot be combined with"),
        (("--gpus-per-node=2", "--ladder=2"), "--ladder cannot be combined with"),
    ],
)
def test_invalid_allocation(
    selection: SelectionHarness, options: tuple[str, ...], message: str
) -> None:
    """Reject invalid or conflicting options before collection."""
    run = selection.refuse(
        DeviceCases.MODULE, "--machine=VR200", *options, "--selection-out-dir={out}"
    )
    run.result.stderr.fnmatch_lines([f"*{message}*"])
    assert not (run.path / DeviceCases.IMPORT_SENTINEL).exists()
    assert not run.written
