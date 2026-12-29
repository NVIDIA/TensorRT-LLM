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
"""Pytest entry point: deselect the tests a target machine cannot run.

    pytest --collect-only -p qa_selection.plugin [--machine=B200] [--ladder=1,4,8]

Load with `-p` on the command line; loading it is what selects. A named machine
is decided from its catalogue profile, touching no hardware. With none named,
the target is this host, recorded as `local`, whose profile `host.py` generates.
Every decision is read from marks. The session header names the target, and a
block after the run breaks the selection down by rung and the deselection by
reason.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from .core.marks import CollectedTest, Mark, default_markers
from .core.report import ArtifactNames, SelectionOutput, SelectionReport
from .core.selection import Selection, SelectionError, SelectionRequest
from .host import LocalProfile, ProbeError, SavedProfileError


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the selection options."""
    SelectionOptions.add_to(parser)


def pytest_configure(config: pytest.Config) -> None:
    """Declare the resource markers, and resolve the target before collection.

    `--help` resolves no target, so it never probes this host.
    """
    MarkerDeclaration.add_to(config)
    if not config.getoption("help"):
        config.stash[SelectionStash.REQUEST] = SelectionOptions.request_from(config)


def pytest_report_header(config: pytest.Config) -> List[str]:
    """Name the target in the session header, which `-q` hides."""
    request = config.stash.get(SelectionStash.REQUEST, None)
    return [] if request is None else [TerminalSummary.header(request)]


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    """Deselect what the target machine cannot run.

    A non-wrapper on purpose: `trylast` orders it against the other
    non-wrappers, xdist and pytest-split among them.
    """
    request = config.stash.get(SelectionStash.REQUEST, None)
    if request is None:
        return

    selection = Selection.of(request, [ItemView.of(item) for item in items])
    config.stash[SelectionStash.SELECTION] = selection

    kept, dropped = selection.partition(items)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept


def pytest_collection_finish(session: pytest.Session) -> None:
    """Build the record and write the artifacts.

    After `modifyitems`, so every other plugin's deselection is already in,
    and before `--collect-only` prints.
    """
    config = session.config
    selection = config.stash.get(SelectionStash.SELECTION, None)
    if selection is None:
        return
    output = selection.report(Path(str(config.rootpath)))
    config.stash[SelectionStash.OUTPUT] = output


def pytest_terminal_summary(terminalreporter) -> None:
    """Render the human-readable block after pytest's own counts."""
    output = terminalreporter.config.stash.get(SelectionStash.OUTPUT, None)
    if output is not None:
        TerminalSummary.render(terminalreporter, output)


class TerminalSummary:
    """What a run prints: a header naming the target, and a block after the run.

    The block states each count, then its parts on indented lines: rungs under
    `selected` when the ladder has several, reasons under `deselected`, most
    frequent first. At `-v`, each reason's node ids follow it.
    """

    TITLE = "qa selection"
    LABEL_WIDTH = 14
    INDENT = "  "

    @classmethod
    def header(cls, request: SelectionRequest) -> str:
        """The one header line: machine, card, node size and ladder.

        For this host, the card's name leads, since `local` does not say it.
        """
        profile = request.profile
        card = f"sm {profile.sm}, {request.effective_gpus_per_node} GPUs/node"
        if request.fixed_topology:
            card += f", {request.nodes} nodes, {request.total_gpus} GPUs total"
        if request.machine == LocalProfile.NAME:
            card = f"{profile.device_name}, {card}"
        return f"{cls.TITLE}: {request.machine} ({card}), ladder {request.ladder}"

    @classmethod
    def render(cls, terminalreporter, output: SelectionOutput) -> None:
        """Write the block through pytest's terminal reporter."""
        terminalreporter.section(cls.TITLE, sep="-")
        for line in cls.lines(output, verbose=terminalreporter.verbosity > 0):
            terminalreporter.line(line)

    @classmethod
    def lines(cls, output: SelectionOutput, verbose: bool) -> List[str]:
        """The block's lines, in order."""
        report = output.report
        target = f"{report.machine}, ladder {report.ladder}"
        if report.topology is not None:
            nodes = report.topology["nodes"]
            per_node = report.topology["gpus_per_node"]
            node_unit = "node" if nodes == 1 else "nodes"
            gpu_unit = "GPU" if per_node == 1 else "GPUs"
            target += f", {nodes} {node_unit} x {per_node} {gpu_unit}"
        lines = [
            cls.line("target", target),
            cls.line("candidates", len(report.outcomes)),
            cls.line("selected", len(report.selected)),
        ]
        if len(report.ladder) > 1:
            lines += [
                cls.line(f"{cls.INDENT}{rung}{ArtifactNames.RUNG_UNIT}", len(outcomes))
                for rung, outcomes in report.rungs.items()
            ]
        lines += cls.deselected_lines(report, verbose)
        if output.written:
            names = " ".join(path.name for path in output.written)
            lines.append(cls.line("written", f"{output.written[0].parent}/: {names}"))
        return lines

    @classmethod
    def deselected_lines(cls, report: SelectionReport, verbose: bool) -> List[str]:
        """The deselected count, then one line per reason with its count.

        A test with several blockers counts under each, as in the record.
        """
        count = len(report.outcomes) - len(report.selected)
        width = len(str(count))
        lines = [cls.line("deselected", count)]
        reasons = sorted(report.deselected_by_reason.items(), key=lambda item: -len(item[1]))
        for reason, nodeids in reasons:
            lines.append(f"{cls.INDENT}{len(nodeids):>{width}}  {reason}")
            if verbose:
                lines += [f"{cls.INDENT}{' ' * width}  {cls.INDENT}{nodeid}" for nodeid in nodeids]
        return lines

    @classmethod
    def line(cls, label: str, value: object) -> str:
        """One `label   value` line, aligned with every other."""
        return f"{label:<{cls.LABEL_WIDTH}}{value}"


class MarkerDeclaration:
    """Declares `core/markers.json`'s markers to a pytest that does not know them."""

    INI = "markers"

    @classmethod
    def add_to(cls, config: pytest.Config) -> None:
        """Declare any marker pytest has not already been told about.

        A no-op inside the integration suite, whose pytest.ini declares all five.
        """
        known = {line.split(":")[0].split("(")[0].strip() for line in config.getini(cls.INI)}
        for line in default_markers().ini_lines():
            if line.split(":")[0] not in known:
                config.addinivalue_line(cls.INI, line)


class SelectionOptions:
    """Select for one machine and either a ladder or a fixed allocation."""

    GROUP = "qa selection"

    MACHINE = "qa_selection_machine"
    NODES = "qa_selection_nodes"
    GPUS_PER_NODE = "qa_selection_gpus_per_node"
    LADDER = "qa_selection_ladder"
    OUT_DIR = "qa_selection_out_dir"

    @classmethod
    def add_to(cls, parser: pytest.Parser) -> None:
        """Register every option this plugin reads."""
        group = parser.getgroup(cls.GROUP, "select tests by target machine")
        group.addoption(
            "--machine",
            dest=cls.MACHINE,
            metavar="NAME",
            default=None,
            choices=SelectionRequest.machines(),
            help="target machine from the profile catalogue; selects for that "
            "profile without touching hardware. Absent: select for this host, "
            "recorded as local, its profile read from the output directory's "
            "local.json when there is one, else generated with nvidia-smi",
        )
        group.addoption(
            "--nodes",
            dest=cls.NODES,
            type=int,
            default=1,
            metavar="N",
            help="number of identical nodes (default 1). Multiple nodes require a fixed "
            "allocation and cannot use --ladder. Selection assumes one MPI rank per GPU. "
            "If the launcher starts fewer ranks, selected tests can skip at run time.",
        )
        group.addoption(
            "--gpus-per-node",
            dest=cls.GPUS_PER_NODE,
            type=int,
            metavar="N",
            help="fix the GPU count per node, even on one node. The count must be between "
            "1 and the profile maximum. Multiple nodes default to that maximum. "
            "This option cannot be combined with --ladder.",
        )
        group.addoption(
            "--ladder",
            dest=cls.LADDER,
            metavar="RUNGS",
            default=None,
            help="ascending GPU counts for one node without --gpus-per-node, e.g. 1,4,8. "
            "Each test goes to the smallest rung that fits. No rung can exceed the node size. "
            "The default is the profile ladder or one full node. An explicit ladder overrides "
            "the profile ladder in the record, including local.json.",
        )
        group.addoption(
            "--selection-out-dir",
            dest=cls.OUT_DIR,
            metavar="DIR",
            default=None,
            help="write <machine>.json and one <machine>-<rung>gpu.ids per "
            "rung here, creating the directory if needed. Absent writes "
            "nothing. Use a separate directory for each topology. Selection rejects "
            "a different recorded topology or any list for this machine that would remain stale.",
        )

    @classmethod
    def request_from(cls, config: pytest.Config) -> SelectionRequest:
        """This run's request: the named machine's, else this host's.

        The one place `core`'s `SelectionError` and `host`'s `ProbeError` and
        `SavedProfileError` become a `pytest.UsageError`.
        """
        machine = config.getoption(cls.MACHINE)
        ladder = config.getoption(cls.LADDER)
        out_dir = config.getoption(cls.OUT_DIR)
        nodes = config.getoption(cls.NODES)
        gpus_per_node = config.getoption(cls.GPUS_PER_NODE)
        try:
            if machine:
                return SelectionRequest.of(
                    machine, ladder, out_dir, nodes=nodes, gpus_per_node=gpus_per_node
                )
            profile = LocalProfile.of(Path(out_dir) if out_dir is not None else None)
            return SelectionRequest.for_profile(
                profile, ladder, out_dir, nodes=nodes, gpus_per_node=gpus_per_node
            )
        except (SelectionError, ProbeError, SavedProfileError) as error:
            raise pytest.UsageError(str(error)) from error


class ItemView:
    """Reduces a pytest item to the `CollectedTest` that `core/` reads.

    Three fields cross this boundary: a mark's name, a resource marker's
    requirement, and a skipif's `reason=`. A skipif's condition is dropped,
    never evaluated or rendered.
    """

    @classmethod
    def of(cls, item: pytest.Item) -> CollectedTest:
        """One item as a `CollectedTest`, marks closest level first."""
        return CollectedTest(
            nodeid=item.nodeid,
            marks=tuple(cls.mark_of(mark) for mark in item.iter_markers()),
        )

    @staticmethod
    def mark_of(mark: pytest.Mark) -> Mark:
        """One mark, reduced to the fields selection is allowed to read."""
        args: Tuple[Any, ...] = ()
        if default_markers().carries_requirement(mark.name):
            args = tuple(mark.args[:1])

        # Keyword form only; `MachineCheck` keys its rules on this string.
        reason = mark.kwargs.get("reason")
        kwargs: Dict[str, Any] = {"reason": reason} if isinstance(reason, str) else {}
        return Mark(name=mark.name, args=args, kwargs=kwargs)


class SelectionStash:
    """The three handoffs between the hooks above, keyed once at import.

    A `StashKey` is identity-based, so each key must stay a single shared
    object. They live here rather than on the records they carry, which are
    `core/` types and may not import pytest.
    """

    REQUEST = pytest.StashKey()
    SELECTION = pytest.StashKey()
    OUTPUT = pytest.StashKey()
