# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The results of the check, with a reason and a remedy for each result."""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import NamedTuple

from . import gitstate, header, policy, render, years

COMMAND = "python -m scripts.copyright_headers"

FAILURE = "failure"
EXCEPTED = "excepted"
ADVISORY = "advisory"
_FAILURE_CODES = (
    "no-header",
    "no-copyright-notice",
    "no-license-statement",
    "invalid-year",
    "license-conflict",
    "license-not-approved",
    "header-not-readable",
)
EXCEPTION_FILE = "scripts/copyright_headers/exceptions.json"

_UNSUPPORTED = "unsupported"

# The time zone in which each year starts first.
_FIRST_TIME_ZONE = timezone(timedelta(hours=14))


class Problem(NamedTuple):
    """One result code for a header, and one sentence that gives the cause."""

    code: str
    reason: str


@dataclass(frozen=True)
class Result:
    """One problem of one file."""

    path: str
    code: str
    level: str
    reason: str
    remedy: tuple[str, ...]


@dataclass(frozen=True)
class ExceptionRecord:
    """A reviewed record that permits one failure code on one path."""

    path: str
    code: str
    reason: str
    review: str


def _exception_error(problem: str) -> policy.PolicyError:
    return policy.PolicyError(f"{EXCEPTION_FILE}: {problem}")


def read_exceptions(text: str) -> list[ExceptionRecord]:
    """Read the exception file and make sure that each record is correct."""
    try:
        content = json.loads(text)
    except json.JSONDecodeError as error:
        raise _exception_error(f"the file is not JSON: {error}") from error
    if not isinstance(content, dict) or content.keys() != {"exceptions"}:
        raise _exception_error("the file must have only the key `exceptions`")
    if not isinstance(content["exceptions"], list):
        raise _exception_error("`exceptions` must be a list")
    names = [field.name for field in dataclasses.fields(ExceptionRecord)]
    records = []
    for item in content["exceptions"]:
        if not isinstance(item, dict) or sorted(item) != sorted(names):
            raise _exception_error(f"each record must have only the fields {', '.join(names)}")
        if not all(isinstance(value, str) and value.strip() for value in item.values()):
            raise _exception_error(f"each field of a record must have a text: {item}")
        record = ExceptionRecord(**item)
        path = PurePosixPath(record.path)
        is_pattern = re.search(r"[*?]", record.path) is not None
        if is_pattern or path.is_absolute() or ".." in path.parts or path.as_posix() != record.path:
            raise _exception_error(f"a record must name one file: {record.path}")
        if record.code not in _FAILURE_CODES:
            raise _exception_error(f"a record cannot permit the code {record.code}")
        if not re.fullmatch(r"#\d+", record.review):
            raise _exception_error(f"the review of {record.path} must have the form #12345")
        records.append(record)
    keys = [(record.path, record.code) for record in records]
    if keys != sorted(set(keys)):
        raise _exception_error(
            "sort the records by path, then by code, and remove duplicate records"
        )
    return records


@dataclass
class Report:
    """The results of one run."""

    results: list[Result] = field(default_factory=list)
    checked: int = 0
    skipped: int = 0

    def count(self, level: str) -> int:
        return sum(result.level == level for result in self.results)

    def text(self) -> str:
        """Return the output of the check."""
        lines = []
        for result in self.results:
            lines.append(f"{result.level} {result.path}: {result.code}: {result.reason}")
            lines.extend(f"  remedy: {remedy}" for remedy in result.remedy)
        lines.extend(self._summary())
        lines.append(
            f"checked: {self.checked}  failures: {self.count(FAILURE)}"
            f"  excepted: {self.count(EXCEPTED)}  advisories: {self.count(ADVISORY)}"
            f"  skipped: {self.skipped}"
        )
        return "\n".join(lines)

    def _summary(self) -> list[str]:
        return []


@dataclass
class Inventory(Report):
    """The results of the full scan, with the counts of all tracked files."""

    commit: str = ""
    by_format: dict[str, Counter[str]] = field(default_factory=dict)
    by_owner_pattern: Counter[str] = field(default_factory=Counter)
    by_license: Counter[str] = field(default_factory=Counter)
    by_exclusion_reason: Counter[str] = field(default_factory=Counter)
    unsupported_files: list[str] = field(default_factory=list)
    unused_exceptions: list[ExceptionRecord] = field(default_factory=list)

    def counts(self) -> dict[str, dict]:
        """Return each group of counts. The names are in alphabetical sequence."""
        failures = Counter(result.code for result in self.results if result.level == FAILURE)
        return {
            "by_format": {
                file_format: dict(sorted(names.items()))
                for file_format, names in sorted(self.by_format.items())
            },
            "by_owner_pattern": dict(sorted(self.by_owner_pattern.items())),
            "by_license": dict(sorted(self.by_license.items())),
            "by_exclusion_reason": dict(sorted(self.by_exclusion_reason.items())),
            "unresolved": dict(sorted(failures.items())),
        }

    def json(self) -> str:
        """Return the inventory report as JSON."""
        report = {
            "commit": self.commit,
            "counts": self.counts(),
            "results": [dataclasses.asdict(result) for result in self.results],
            "unsupported_files": self.unsupported_files,
            "unused_exceptions": [dataclasses.asdict(record) for record in self.unused_exceptions],
        }
        return json.dumps(report, indent=2)

    def _summary(self) -> list[str]:
        lines = ["", f"commit: {self.commit}"]
        for title, group in self.counts().items():
            lines.append(f"{title}:")
            for name, value in group.items():
                if isinstance(value, dict):
                    lines.append(f"  {name}: {sum(value.values())}")
                    lines.extend(f"    {key}: {number}" for key, number in value.items())
                else:
                    lines.append(f"  {name}: {value}")
        lines.append(f"unused_exceptions: {len(self.unused_exceptions)}")
        lines.extend(f"  {record.path}: {record.code}" for record in self.unused_exceptions)
        return [*lines, ""]


def latest_year(now: datetime) -> int:
    """Return the year of the first time zone. A later year is a future year in each time zone."""
    return now.astimezone(_FIRST_TIME_ZONE).year


def header_problems(parsed: header.Header, now: datetime) -> list[Problem]:
    """Return the problems that the header shows without Git."""
    if parsed.header_class == header.NONE:
        reason = "the file has no copyright notice and no license statement"
        if parsed.has_misplaced_notice:
            reason = "the notice or the license is not in comments at the top of the file"
        return [Problem("no-header", reason)]
    problems = []
    if not parsed.notices:
        problems.append(Problem("no-copyright-notice", "the header has no copyright notice"))
    elif not parsed.has_license:
        reason = "the header has no license statement"
        if parsed.license_statements:
            reason = "the Apache 2.0 text is not complete, and the header has no SPDX identifier"
        problems.append(Problem("no-license-statement", reason))
    conflict = parsed.conflicting_licenses()
    if conflict:
        reason = f"the licenses {conflict[0]} and {conflict[1]} are for the same notice"
        problems.append(Problem("license-conflict", reason))
    if parsed.license_problem:
        problems.append(Problem("license-not-approved", parsed.license_problem))
    incorrect = [
        f'"{notice.text}" {problem}'
        for notice in parsed.nvidia_notices
        if (problem := years.year_problem(notice, latest_year(now)))
    ]
    if incorrect:
        problems.append(Problem("invalid-year", "; ".join(incorrect)))
    duplicates = [
        f'"{notice.text}" has a range of one year'
        for notice in parsed.nvidia_notices
        if notice.years and notice.years.has_duplicate_range
    ]
    if duplicates and not incorrect:
        problems.append(Problem("duplicate-year-range", "; ".join(duplicates)))
    return problems


@dataclass(frozen=True)
class EarlierVersion:
    """The content of a file before its change."""

    path: str
    data: bytes

    def name(self, current_path: str) -> str:
        """Return the name of this version in a message about the current file."""
        return "the earlier version" if self.path == current_path else self.path

    @property
    def has_header(self) -> bool:
        """Tell if the check can read a notice or a license in the header."""
        parsed = self.parse()
        return parsed is not None and parsed.header_class != header.NONE

    def parse(self) -> header.Header | None:
        """Return the header, or None if the check cannot read it."""
        try:
            return header.parse(self.data, self.path)
        except header.HeaderError:
            return None


@dataclass(frozen=True)
class _Examination:
    """The header of one file, its problems, and the facts that select the remedies."""

    path: str
    problems: list[Problem]
    parsed: header.Header | None = None
    # A new file has no earlier version.
    version: EarlierVersion | None = None


def _remedies(code: str, file: _Examination, now: datetime) -> tuple[str, ...]:
    """Return the actions that can correct one problem."""
    name = shlex.quote(file.path)
    if code == "no-header":
        return _missing_header_remedies(file, name)
    if code == "year-reminder":
        # Give the command only if the fix does not refuse the header. The content has no effect.
        outcome = render.change_end_year(b"", file.parsed, now.year, latest_year(now))
        if outcome.status == render.REFUSED:
            return (
                "After a meaningful NVIDIA change, get a review of the NVIDIA years. "
                "Do not change the other notices.",
            )
        return (
            f"After a meaningful NVIDIA change, run: {COMMAND} --fix --meaningful-edit "
            f"--year YYYY -- {name}",
            "A move, a format change, or a trivial correction needs no new year.",
        )
    if code == "duplicate-year-range":
        outcome = render.use_single_year(b"", file.parsed, latest_year(now))
        if outcome.status == render.REFUSED:
            return ("Get a review. Then change the range to one year manually.",)
        return (f"Run: {COMMAND} --fix --single-year -- {name}",)
    if code == "lost-notice":
        return (
            f"If the file has code of {file.version.name(file.path)}, put these parts back. "
            "Keep their text and their years.",
        )
    return _REMEDIES[code]


def _missing_header_remedies(file: _Examination, name: str) -> tuple[str, ...]:
    if file.version and file.version.has_header:
        return (f"Put the header of {file.version.name(file.path)} back.",)
    if file.parsed.has_misplaced_notice:
        return (
            "For NVIDIA work, move the notice and the license to comments at the top of the file.",
            f"For a different owner, keep the file as it is. {_ADD_EXCEPTION}",
        )
    if file.parsed.names_source:
        return (
            "The file names the source of its code. Add the copyright notices and the license of "
            "that source, and get a review.",
        )
    if policy.is_below(file.path, policy.UNCONFIRMED_LICENSE_DIRECTORIES):
        return (
            "The OSS compliance team must confirm the license and the history of the file. Then "
            "add the header manually.",
        )
    other_source = (
        "For code from a different file or project, add the copyright notices and the license of "
        "the source. Keep their years."
    )
    if file.version is None:
        return (
            "For original NVIDIA work, run this command with the creation year: "
            f"{COMMAND} --fix --new-nvidia --year YYYY -- {name}",
            # In advisory mode, the commit continues, and the first command is then not sufficient.
            "If a commit already has the file, also give the year of the last meaningful change: "
            f"{COMMAND} --fix --new-nvidia --year YYYY --last-year YYYY -- {name}",
            other_source,
        )
    evidence = [
        f"For evidence of the years, run: {COMMAND} --history -- {shlex.quote(file.version.path)}"
    ]
    if file.version.path != file.path:
        # Before the commit, the new path has no commits. After it, the move is the last commit of
        # the earlier path.
        evidence.append(f"After the commit, use the new path: {COMMAND} --history -- {name}")
    return (
        "For original NVIDIA work, run this command with the creation year and the year of the "
        f"last meaningful change: {COMMAND} --fix --new-nvidia --year YYYY --last-year YYYY "
        f"-- {name}",
        *evidence,
        other_source,
    )


_ADD_EXCEPTION = f"Get a review, and add an exception to {EXCEPTION_FILE}."
_REMEDIES = {
    "no-copyright-notice": (
        "Add the copyright notice of the owner before the license.",
        f"If the source of the code gives no notice, keep the header. {_ADD_EXCEPTION}",
    ),
    "no-license-statement": (
        "Add the license of the file. An SPDX-License-Identifier line is sufficient for this check.",
        f"In {' and '.join(policy.FULL_TEXT_DIRECTORIES)}, the hook check-cpp-licenses also needs "
        "the full Apache 2.0 text of CODING_GUIDELINES.md.",
    ),
    "invalid-year": (
        "Correct the notice manually. "
        "Use the creation year and the year of the last meaningful change.",
        f"If the notice is a template, keep it. {_ADD_EXCEPTION}",
    ),
    "license-conflict": ("Get a review of the license. Then correct the header manually.",),
    "license-not-approved": (
        "Get a review of the license. Do not add a second license.",
        f"The approved identifiers are {', '.join(policy.APPROVED_LICENSES)}. "
        "If the identifier has an error, correct it.",
    ),
    "header-not-readable": (f"Correct the header. If that is not possible: {_ADD_EXCEPTION}",),
    "unused-exception": (f"Remove the record from {EXCEPTION_FILE}.",),
}


class Examiner:
    """The rules of one command for the files of one repository."""

    def __init__(self, repository: gitstate.Repository, command: str, now: datetime) -> None:
        self._repository = repository
        self._command = command
        self._now = now

    def read(self, paths: Sequence[str]) -> Iterator[policy.SourceFile]:
        """Read the files that can have a supported format, and find the path class of each file."""
        rules = self._path_rules(paths)
        for path in paths:
            yield policy.read_source(self._repository.root, path, rules, header.READ_LIMIT)

    def _exceptions(self) -> dict[tuple[str, str], ExceptionRecord]:
        file = self._repository.root / EXCEPTION_FILE
        records = read_exceptions(file.read_text(encoding="utf-8")) if file.is_file() else []
        return {(record.path, record.code): record for record in records}

    def _path_rules(self, paths: Sequence[str]) -> policy.PathRules:
        attributes = self._repository.attributes(paths)
        if self._command == policy.CHECK:
            return policy.PathRules(self._command, attributes=attributes)
        root = self._repository.root
        tracked = self._repository.tracked_files
        configuration = root / policy.PRE_COMMIT_CONFIGURATION
        exclusion = None
        if configuration.is_file():
            exclusion = policy.read_global_exclusion(configuration.read_text(encoding="utf-8"))
        locks = [path for path in tracked if path.split("/")[-1] == policy.VENDOR_LOCK_NAME]
        return policy.PathRules(
            self._command,
            exclusion=exclusion,
            vendor_trees=tuple(
                tree
                for lock in locks
                for tree in policy.read_vendor_trees(
                    (root / lock).read_text(encoding="utf-8"), lock
                )
            ),
            submodules=tuple(
                path for path, mode in tracked.items() if mode == gitstate.SUBMODULE_MODE
            ),
            attributes=attributes,
        )

    def earlier_versions(self, paths: Iterable[str]) -> dict[str, EarlierVersion]:
        """Return the earlier version of each file that the index changes.

        A renamed file or a copied file has an earlier version only if its code is the same.
        """
        changes = self._repository.index_changes(paths)
        blobs = self._repository.blobs({change.old_blob for change in changes.values()})
        versions = {}
        for path, change in changes.items():
            data = blobs[change.old_blob]
            if change.old_path != path:
                file = self._repository.root / path
                if not file.is_file() or not header.is_same_work(
                    data, change.old_path, file.read_bytes(), path
                ):
                    continue
            versions[path] = EarlierVersion(change.old_path, data)
        return versions

    def versions_in_head(self, paths: Iterable[str]) -> dict[str, EarlierVersion]:
        """Return the version of each file that is in the last commit under the same path."""
        files = self._repository.files_in_head(paths)
        blobs = self._repository.blobs(set(files.values()))
        return {path: EarlierVersion(path, blobs[blob]) for path, blob in files.items()}

    def check(self, paths: Sequence[str]) -> Report:
        """Examine the header of each named file."""
        exceptions = self._exceptions()
        sources = list(self.read(paths))
        approved = [source for source in sources if source.path_class == policy.APPROVED]
        report = Report(checked=len(approved), skipped=len(sources) - len(approved))
        versions = self.earlier_versions(source.path for source in approved)
        files = []
        for source in approved:
            file = self._examine(source, versions.get(source.path))
            if file.parsed and file.version:
                file.problems.extend(self._change_problems(file))
            unused = sorted(
                code
                for path, code in exceptions
                if path == source.path and code not in {problem.code for problem in file.problems}
            )
            for code in unused:
                reason = f"the exception for {code} has no effect"
                file.problems.append(Problem("unused-exception", reason))
            files.append(file)
        # The remedy for a new file is different. Ask Git only when a file has no header.
        missing = {f.path for f in files for problem in f.problems if problem.code == "no-header"}
        in_head = self.versions_in_head(missing - versions.keys())
        for file in files:
            if file.path in in_head:
                file = dataclasses.replace(file, version=in_head[file.path])
            report.results += self._results(file, exceptions)
        return report

    def scan(self) -> Inventory:
        """Examine each tracked file. The state of the index has no effect."""
        inventory = Inventory(commit=self._repository.commit())
        exceptions = self._exceptions()
        for source in self.read(list(self._repository.tracked_files)):
            file_format = policy.find_format(source.path, source.data) or _UNSUPPORTED
            names = inventory.by_format.setdefault(file_format, Counter())
            names[policy.format_name(source.path)] += 1
            if source.path_class != policy.APPROVED:
                inventory.skipped += 1
                inventory.by_exclusion_reason[source.path_class] += 1
                if source.path_class == policy.UNSUPPORTED_FORMAT:
                    inventory.unsupported_files.append(source.path)
                continue
            inventory.checked += 1
            # A tracked file is not new. Thus the scan uses it as its own earlier version.
            file = self._examine(source, EarlierVersion(source.path, source.data))
            if file.parsed:
                inventory.by_owner_pattern[file.parsed.header_class] += 1
                inventory.by_license[", ".join(file.parsed.license_names) or "none"] += 1
            inventory.results += self._results(file, exceptions)
        used = {(result.path, result.code) for result in inventory.results}
        inventory.unused_exceptions = [
            record for key, record in exceptions.items() if key not in used
        ]
        return inventory

    def _examine(self, source: policy.SourceFile, version: EarlierVersion | None) -> _Examination:
        """Find the problems that do not depend on the index."""
        try:
            parsed = header.parse(source.data, source.path)
        except header.HeaderError as error:
            return _Examination(source.path, [Problem("header-not-readable", str(error))])
        return _Examination(source.path, header_problems(parsed, self._now), parsed, version)

    def _change_problems(self, file: _Examination) -> Iterator[Problem]:
        """Find the advisories that need the earlier version of a changed file."""
        ends = [notice.years.last for notice in file.parsed.nvidia_notices if notice.years]
        if file.version.path == file.path and ends and max(ends) < self._now.year:
            reason = f"the end year {max(ends)} is before the current year, and the file changed"
            yield Problem("year-reminder", reason)
        earlier = file.version.parse()
        lost = header.lost_parts(earlier, file.parsed, latest_year(self._now)) if earlier else []
        if lost:
            name = file.version.name(file.path)
            reason = f"the header does not have these parts of {name}: " + "; ".join(lost)
            yield Problem("lost-notice", reason)

    def _results(
        self, file: _Examination, exceptions: dict[tuple[str, str], ExceptionRecord]
    ) -> list[Result]:
        results = []
        for code, reason in file.problems:
            level = FAILURE if code in _FAILURE_CODES else ADVISORY
            if (file.path, code) in exceptions:
                results.append(Result(file.path, code, EXCEPTED, reason, ()))
            else:
                remedies = _remedies(code, file, self._now)
                results.append(Result(file.path, code, level, reason, remedies))
        return results
