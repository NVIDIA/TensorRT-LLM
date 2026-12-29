# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Command line of the copyright header check."""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from collections.abc import Collection
from datetime import datetime
from pathlib import Path

from . import check, gitstate, header, policy, render


def _year(text: str) -> int:
    if not re.fullmatch(r"(?:19|20)\d\d", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a year with four digits")
    return int(text)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=check.COMMAND,
        description="Check and repair copyright and license headers.",
        # An abbreviated option can state a fact that the author did not want to confirm.
        allow_abbrev=False,
    )
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--check", action="store_true", help="examine the named files")
    command.add_argument("--scan", action="store_true", help="examine each tracked file")
    command.add_argument("--fix", action="store_true", help="change the header of the named files")
    command.add_argument(
        "--history", action="store_true", help="show the commit years of the named files"
    )
    parser.add_argument(
        "--advisory", action="store_true", help="report each failure, but exit with 0"
    )
    parser.add_argument("--format", choices=("text", "json"), help="output format of --scan")
    fix = parser.add_mutually_exclusive_group()
    fix.add_argument(
        "--new-nvidia",
        action="store_true",
        help="add a header; you confirm that each file is original NVIDIA work",
    )
    fix.add_argument(
        "--meaningful-edit",
        action="store_true",
        help="change the end year; you confirm a meaningful NVIDIA change to each file",
    )
    fix.add_argument(
        "--single-year", action="store_true", help="change a range such as 2026-2026 to 2026"
    )
    parser.add_argument(
        "--year", type=_year, help="the creation year, or the year of the meaningful change"
    )
    parser.add_argument(
        "--last-year",
        type=_year,
        help="the year of the last meaningful change; --new-nvidia needs it for a file that is "
        "not new",
    )
    parser.add_argument("files", nargs="*", metavar="FILE", help="files of the repository")
    return parser


def _validate(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse an option that has no effect on the command."""
    if arguments.scan and arguments.files:
        parser.error("--scan examines each tracked file. Do not name files")
    if not arguments.scan and not arguments.files:
        parser.error("name one or more files")
    if arguments.advisory and not (arguments.check or arguments.scan):
        parser.error("--advisory applies to --check and --scan")
    if arguments.format and not arguments.scan:
        parser.error("--format applies to --scan")
    fixes = (arguments.new_nvidia, arguments.meaningful_edit, arguments.single_year)
    if arguments.fix != any(fixes):
        parser.error("use --fix with one of --new-nvidia, --meaningful-edit, and --single-year")
    needs_year = arguments.new_nvidia or arguments.meaningful_edit
    if needs_year and arguments.year is None:
        parser.error("--new-nvidia and --meaningful-edit need --year")
    if arguments.year is not None and not needs_year:
        parser.error("--year applies to --new-nvidia and --meaningful-edit")
    if arguments.last_year is not None:
        if not arguments.new_nvidia:
            parser.error("--last-year applies to --new-nvidia")
        if arguments.last_year < arguments.year:
            parser.error("--last-year is before --year")


def _named_paths(repository: gitstate.Repository, files: list[str]) -> list[str]:
    """Return each named file one time, with a path relative to the repository root."""
    paths = [policy.repository_path(file, repository.root) for file in files]
    return list(dict.fromkeys(paths))


_REFUSALS = {
    policy.UNSUPPORTED_FORMAT: "the format is not supported. If necessary, change the header manually",
    policy.EMPTY_FILE: "the file has no content, and needs no header",
    policy.NOT_ON_DISK: "the file is not on the disk. Correct the path",
}


def _plan(
    path: str, data: bytes, arguments: argparse.Namespace, latest_year: int
) -> render.Outcome:
    """Find the change that a fix makes to one file."""
    if arguments.year and max(arguments.year, arguments.last_year or 0) > latest_year:
        return render.refuse("the year is after the current year")
    try:
        parsed = header.parse(data, path)
    except header.HeaderError as error:
        return render.refuse(f"the check cannot read the header: {error}")
    if arguments.new_nvidia:
        last_year = arguments.last_year or arguments.year
        return render.add_header(data, path, parsed, arguments.year, last_year)
    if arguments.meaningful_edit:
        return render.change_end_year(data, parsed, arguments.year, latest_year)
    return render.use_single_year(data, parsed, latest_year)


def _fix(repository: gitstate.Repository, arguments: argparse.Namespace, now: datetime) -> int:
    """Change the header of each named file, and print the result of each file."""
    examiner = check.Examiner(repository, policy.FIX, now)
    sources = list(examiner.read(_named_paths(repository, arguments.files)))
    approved = [source.path for source in sources if source.path_class == policy.APPROVED]
    changed = repository.changed_files(approved)
    versions = examiner.versions_in_head(approved) | examiner.earlier_versions(approved)
    fixed, refused = [], 0
    for source in sources:
        file = repository.root / source.path
        if source.path_class != policy.APPROVED:
            outcome = render.refuse(source.refusal or _REFUSALS[source.path_class])
        else:
            outcome = _plan(source.path, file.read_bytes(), arguments, check.latest_year(now))
        caution = ""
        if outcome.data is not None:
            version = versions.get(source.path)
            if changed.get(source.path):
                outcome = render.refuse(
                    "the index and the work tree have different changes. Add the file to the index"
                )
            elif arguments.new_nvidia and version and version.has_header:
                name = version.name(source.path)
                outcome = render.refuse(f"{name} has a header. Put that header back")
            elif arguments.new_nvidia and version and arguments.last_year is None:
                outcome = render.refuse(
                    "the file is not new. Also give the year of the last meaningful change with "
                    "--last-year"
                )
            else:
                render.write_file(file, outcome.data)
                fixed.append(source.path)
                if arguments.meaningful_edit and version and source.path not in changed:
                    caution = "the file had no change. Make sure that a commit has the change"
        refused += outcome.status == render.REFUSED
        print(f"{outcome.status} {source.path}: {outcome.message}")
        if caution:
            print(f"  caution: {caution}.")
    if fixed:
        _print_next_steps(fixed, repository.tracked_files)
    return int(refused > 0)


def _print_next_steps(fixed: list[str], tracked: Collection[str]) -> None:
    """Print the commands that show the changes of a fix and add them."""
    known = [shlex.quote(path) for path in fixed if path in tracked]
    # `git diff` does not show a file that is not in the index.
    unknown = [shlex.quote(path) for path in fixed if path not in tracked]
    print("The fix did not change the index. Examine the changes, add them, and check again:")
    if known:
        print(f"  git diff -- {' '.join(known)}")
    if unknown:
        print(f"  head -n 20 -- {' '.join(unknown)}")
    print(f"  git add -- {' '.join(known + unknown)}")
    print("  pre-commit run copyright-headers")


def _first_notice_year(file: Path, path: str) -> int | None:
    """Return the first year of the NVIDIA notices, if the header is readable."""
    if not file.is_file():
        return None
    try:
        parsed = header.parse(file.read_bytes(), path)
    except header.HeaderError:
        return None
    return min((n.years.first for n in parsed.nvidia_notices if n.years), default=None)


def _lifetimes(repository: gitstate.Repository, path: str) -> list[gitstate.Lifetime]:
    """Return the commits of a file under its path, and then under each earlier path."""
    lifetimes = []
    lifetime = repository.lifetime(path)
    while lifetime:
        lifetimes.append(lifetime)
        commit, path = lifetime.first_commit, lifetime.path
        earlier_path = repository.earlier_path(commit, path)
        if earlier_path is None:
            break
        # In a partial clone, each rename has the same content before and after it.
        if not repository.is_partial and not header.is_same_work(
            repository.blob_at(f"{commit}^1", earlier_path),
            earlier_path,
            repository.blob_at(commit, path),
            path,
        ):
            break
        lifetime = repository.lifetime(earlier_path, f"{commit}^1")
    return lifetimes


def _history(repository: gitstate.Repository, files: list[str]) -> int:
    """Print the commit years of each file. The author decides if the years are correct."""
    cautions = []
    if repository.is_shallow:
        cautions.append("the clone is shallow. The first commit can be absent")
    if repository.is_partial:
        cautions.append("the clone is partial. The command finds only a rename with no change")
    for path in _named_paths(repository, files):
        path_cautions = list(cautions)
        lifetimes = _lifetimes(repository, path)
        if not lifetimes:
            print(f"{path}: no commits")
            path_cautions.append("Git has no evidence for this file")
        for position, lifetime in enumerate(lifetimes):
            print(
                f"{'  earlier path ' if position else ''}{lifetime.path}: "
                f"first commit {lifetime.first_year} ({lifetime.first_commit}), "
                f"last commit {lifetime.last_year} ({lifetime.last_commit})"
            )
        if lifetimes:
            if not all(lifetime.has_sequence for lifetime in lifetimes):
                path_cautions.append("the dates of the commits are not in sequence")
            first_year = min(lifetime.first_year for lifetime in lifetimes)
            notice_year = _first_notice_year(repository.root / path, path)
            if notice_year and notice_year < first_year:
                path_cautions.append(f"the notice starts in {notice_year}, before the first commit")
        for caution in path_cautions:
            print(f"  caution: {caution}. Use a different record of the years.")
    print("The years are only evidence. The first commit can be an import of older work,")
    print("and the last commit can be a trivial correction. Confirm the years before you use them.")
    return 0


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    """Run one command and return its exit code."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    _validate(parser, arguments)
    now = now or datetime.now().astimezone()
    try:
        repository = gitstate.Repository(Path.cwd())
        if arguments.scan:
            report = check.Examiner(repository, policy.SCAN, now).scan()
            print(report.json() if arguments.format == "json" else report.text())
        elif arguments.check:
            paths = _named_paths(repository, arguments.files)
            report = check.Examiner(repository, policy.CHECK, now).check(paths)
            print(report.text())
        elif arguments.fix:
            return _fix(repository, arguments, now)
        else:
            return _history(repository, arguments.files)
    except (policy.PathError, policy.PolicyError) as error:
        print(f"{check.COMMAND}: error: {error}", file=sys.stderr)
        return 2
    except (gitstate.GitError, OSError) as error:
        print(f"{check.COMMAND}: error: {error}", file=sys.stderr)
        # An advisory check must not prevent a commit when Git or the disk has a problem.
        return 0 if arguments.check and arguments.advisory else 2
    return int(report.count(check.FAILURE) > 0 and not arguments.advisory)


if __name__ == "__main__":
    # A file name can contain bytes that the encoding of the output does not have.
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
