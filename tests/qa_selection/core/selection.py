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
"""The entry `plugin.py` calls: one run's request, and its outcome per test.

    SelectionRequest.of(machine, ladder, out_dir)            -> a catalogue machine's request
    SelectionRequest.for_profile(profile, ladder, out_dir)   -> a generated profile's request
    Selection.of(request, tests)                             -> one Outcome per test, in order
    selection.partition(items)                               -> (selected, deselected)
    selection.report(rootdir)                                -> SelectionOutput

A request is recorded under its profile's name. Raises `SelectionError`, whose
message names the option to fix.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, TypeVar

from .ladder import GpuDemand, Ladder
from .machine import MachineCheck, MachineProfile, ProfileConfigError, default_catalog
from .marks import CollectedTest
from .report import ArtifactNames, Outcome, SelectionOutput, SelectionReport

T = TypeVar("T")


@dataclass(frozen=True)
class Selection:
    """One run's outcomes, in the order the tests were given."""

    request: SelectionRequest
    outcomes: Tuple[Outcome, ...]

    @classmethod
    def of(cls, request: SelectionRequest, tests: Sequence[CollectedTest]) -> Selection:
        """Each test's outcome on the request's machine and ladder."""
        check = MachineCheck(request.profile)
        return cls(
            request=request,
            outcomes=tuple(cls.outcome_of(test, check, request) for test in tests),
        )

    @staticmethod
    def outcome_of(test: CollectedTest, check: MachineCheck, request: SelectionRequest) -> Outcome:
        """Check the card and the available GPU capacity independently."""
        demand = GpuDemand.of(test)
        requirements = None
        required_gpus: int | None = demand.required_gpus
        if request.fixed_topology:
            if demand.assumed:
                required_gpus = None
            per_node = request.effective_gpus_per_node
            blockers = demand.topology_blockers(per_node, request.total_gpus)
            rung = None if blockers else per_node
            requirements = {
                "min_gpus_per_node": demand.min_gpus_per_node,
                "min_mpi_world_size": demand.min_mpi_world_size,
            }
        else:
            blocker = demand.blocker_against(request.ladder)
            blockers = (blocker,) if blocker else ()
            rung = demand.assign_rung(request.ladder)
        return Outcome(
            nodeid=test.nodeid,
            blockers=check.blockers(test) + blockers,
            required_gpus=required_gpus,
            required_gpus_from=demand.required_gpus_from,
            rung=rung,
            requirements=requirements,
        )

    def partition(self, items: Sequence[T]) -> Tuple[List[T], List[T]]:
        """`items` split into (selected, deselected), paired with `outcomes` by position."""
        kept: List[T] = []
        dropped: List[T] = []
        for item, outcome in zip(items, self.outcomes):
            (kept if outcome.selected else dropped).append(item)
        return kept, dropped

    def report(self, rootdir: Path) -> SelectionOutput:
        """The run's record, written to the request's `out_dir` when it has one."""
        request = self.request
        report = SelectionReport.of(
            request.profile, request.ladder, self.outcomes, rootdir, request.topology
        )
        return SelectionOutput.of(report, request.out_dir)


@dataclass(frozen=True)
class SelectionRequest:
    """One run's target: the machine's profile, its ladder, and where to write."""

    machine: str
    profile: MachineProfile
    ladder: Ladder
    out_dir: Optional[Path]
    nodes: int = 1
    gpus_per_node: int | None = None

    @property
    def fixed_topology(self) -> bool:
        """A fixed allocation uses one rung for the GPU count on each node."""
        return self.nodes > 1 or self.gpus_per_node is not None

    @property
    def effective_gpus_per_node(self) -> int:
        """Use a full node unless the caller specifies a smaller allocation."""
        return self.profile.max_gpu_per_node if self.gpus_per_node is None else self.gpus_per_node

    @property
    def total_gpus(self) -> int:
        """Capacity across all nodes in this request."""
        return self.nodes * self.effective_gpus_per_node

    @property
    def topology(self) -> dict[str, int] | None:
        """The topology in the record. Ladder runs omit this field."""
        if not self.fixed_topology:
            return None
        return {
            "nodes": self.nodes,
            "gpus_per_node": self.effective_gpus_per_node,
            "total_gpus": self.total_gpus,
        }

    @classmethod
    def of(
        cls,
        machine: str,
        ladder: Optional[str] = None,
        out_dir: Optional[str] = None,
        *,
        nodes: int = 1,
        gpus_per_node: int | None = None,
    ) -> SelectionRequest:
        """The request for the catalogue machine `machine`."""
        return cls.for_profile(
            cls.profile_for(machine), ladder, out_dir, nodes=nodes, gpus_per_node=gpus_per_node
        )

    @classmethod
    def for_profile(
        cls,
        profile: MachineProfile,
        ladder: Optional[str] = None,
        out_dir: Optional[str] = None,
        *,
        nodes: int = 1,
        gpus_per_node: int | None = None,
    ) -> SelectionRequest:
        """Validate the allocation and output directory before collection.

        An explicit ladder replaces the profile's ladder in the record.
        A fixed allocation preserves the profile and records its topology separately.
        """
        if nodes < 1:
            raise SelectionError("--nodes must be a positive integer")
        if gpus_per_node is not None and not 1 <= gpus_per_node <= profile.max_gpu_per_node:
            raise SelectionError(
                f"--gpus-per-node must be between 1 and {profile.max_gpu_per_node} for {profile.name}"
            )
        if nodes > 1 or gpus_per_node is not None:
            if ladder is not None:
                raise SelectionError(
                    "--ladder cannot be combined with --gpus-per-node or multiple nodes"
                )
            parsed_ladder = Ladder.of([gpus_per_node or profile.max_gpu_per_node])
        else:
            parsed_ladder = cls.ladder_for(ladder, profile)
            if ladder is not None:
                profile = dataclasses.replace(profile, ladder=tuple(parsed_ladder))
        request = cls(
            machine=profile.name,
            profile=profile,
            ladder=parsed_ladder,
            out_dir=cls.out_dir_for(out_dir, profile.name, parsed_ladder),
            nodes=nodes,
            gpus_per_node=gpus_per_node,
        )
        if request.out_dir is not None:
            request.check_topology(request.out_dir / ArtifactNames.record(request.machine))
        return request

    def check_topology(self, path: Path) -> None:
        """Protect lists that share a filename across different allocations."""
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SelectionError(f"--selection-out-dir: cannot read {path}: {error}") from error
        if not isinstance(previous, dict):
            raise SelectionError(f"--selection-out-dir: expected a JSON object in {path}")
        # A caller can seed local.json with a profile before the first selection.
        if "tests" not in previous and "topology" not in previous and "profile" in previous:
            return
        if previous.get("topology") != self.topology:
            raise SelectionError(
                f"--selection-out-dir: {path} records a different topology. "
                "Use a separate output directory for each topology."
            )

    @classmethod
    def out_dir_for(cls, text: Optional[str], machine: str, ladder: Ladder) -> Optional[Path]:
        """The output directory, created, or None when none was named."""
        if text is None:
            return None
        out_dir = Path(text)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise SelectionError(
                f"--selection-out-dir: cannot create {str(out_dir)!r}: {error.strerror}"
            ) from error
        cls.check_no_orphans(out_dir, machine, ladder)
        return out_dir

    @staticmethod
    def check_no_orphans(out_dir: Path, machine: str, ladder: Ladder) -> None:
        """Refuse `out_dir` when it holds a file of `machine`'s that this run does not write."""
        orphans = ArtifactNames.orphans_in(out_dir, machine, ladder)
        if not orphans:
            return
        writes = ArtifactNames.written_by(machine, ladder)
        raise SelectionError(
            f"--selection-out-dir: {str(out_dir)!r} already holds "
            f"{', '.join(orphans)} for {machine}, which this run does not overwrite; "
            f"it writes {', '.join(writes)}. "
            f"Remove the leftover file(s), or write to a different directory"
        )

    @staticmethod
    def ladder_for(text: Optional[str], profile: MachineProfile) -> Ladder:
        """The parsed `--ladder`, or the profile's default ladder; no rung may exceed the node."""
        if text is None:
            return profile.default_ladder
        try:
            ladder = Ladder.parse(text)
        except ValueError as error:
            raise SelectionError(f"--ladder: {error}")
        if ladder.largest > profile.max_gpu_per_node:
            raise SelectionError(
                f"--ladder: rung {ladder.largest} exceeds {profile.name}, which has "
                f"{profile.max_gpu_per_node} GPUs per node"
            )
        return ladder

    @staticmethod
    def machines() -> Optional[List[str]]:
        """Every name `--machine` accepts, or None when the catalogue is unreadable."""
        try:
            return sorted(default_catalog())
        except (ProfileConfigError, OSError):
            return None

    @staticmethod
    def profile_for(machine: str) -> MachineProfile:
        """The named machine's profile."""
        try:
            catalog = default_catalog()
        except (ProfileConfigError, OSError) as error:
            raise SelectionError(f"--machine: cannot read the machine catalogue: {error}")
        try:
            return catalog.profile_for(machine)
        except KeyError as error:
            raise SelectionError(f"--machine: {error.args[0]}")


class SelectionError(ValueError):
    """A usage error; the message names the option to fix."""
