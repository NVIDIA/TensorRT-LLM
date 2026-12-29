# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""All calls to Git. No function writes the index or the work tree.

The functions use only the commands that give the same result with each user configuration.
"""

from __future__ import annotations

import functools
import os
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

SUBMODULE_MODE = "160000"


class GitError(RuntimeError):
    """Git is not available, or a Git command failed."""


@dataclass(frozen=True)
class Record:
    """One file of a comparison between two trees."""

    status: str
    old_blob: str
    new_blob: str
    old_path: str
    path: str


@dataclass(frozen=True)
class Lifetime:
    """The first commit and the last commit of a file under one path."""

    path: str
    first_commit: str
    first_year: int
    last_commit: str
    last_year: int
    has_sequence: bool


def _fields(output: bytes) -> list[str]:
    """Divide the output of a command that has the option `-z`."""
    return [os.fsdecode(field) for field in output.split(b"\0")[:-1]]


def _records(output: bytes) -> list[Record]:
    """Read the output of a comparison that has the options `--raw` and `-z`."""
    records = []
    fields = iter(_fields(output))
    for entry in fields:
        _, _, old_blob, new_blob, status = entry.split(" ")
        old_path = path = next(fields)
        if status[0] in "RC":
            path = next(fields)
        records.append(Record(status[0], old_blob, new_blob, old_path, path))
    return records


def _moved_files(records: Iterable[Record]) -> dict[str, Record]:
    """Return a deleted file for each file name. The caller must compare the contents."""
    return {record.path.split("/")[-1]: record for record in records if record.status == "D"}


class Repository:
    """The Git repository that contains a directory."""

    def __init__(self, directory: Path) -> None:
        self.root = directory
        top_level = self._git("rev-parse", "--show-toplevel")
        self.root = Path(os.fsdecode(top_level.removesuffix(b"\n")))

    def _run(
        self, arguments: Sequence[str], stdin: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        # A hook gets variables that select the index of the commit. Thus keep the environment.
        # The options prevent a write to the index and a start of a file system monitor.
        options = ["--no-optional-locks", "--literal-pathspecs", "-c", "core.fsmonitor=false"]
        try:
            return subprocess.run(
                ["git", *options, *arguments],
                cwd=self.root,
                input=stdin,
                stdin=subprocess.DEVNULL if stdin is None else None,
                capture_output=True,
            )
        except FileNotFoundError as error:
            raise GitError(f"cannot start Git: {error}") from error

    def _git(self, *arguments: str, stdin: bytes | None = None) -> bytes:
        result = self._run(arguments, stdin)
        if result.returncode:
            message = result.stderr.decode(errors="replace").strip()
            raise GitError(f"git {arguments[0]} failed: {message}")
        return result.stdout

    @functools.cached_property
    def tracked_files(self) -> dict[str, str]:
        """Return the mode of each file in the index."""
        files = {}
        for entry in _fields(self._git("ls-files", "--stage", "-z")):
            information, _, path = entry.partition("\t")
            files[path] = information.split(" ")[0]
        return files

    def _staged_records(self, *options: str) -> list[Record]:
        comparison = ("--cached", "--ita-invisible-in-index", "--raw", "--no-abbrev", "-z")
        return _records(self._git("diff-index", *comparison, *options, "HEAD", "--"))

    def index_changes(self, paths: Iterable[str]) -> dict[str, Record]:
        """Return the record with the earlier version of each named file that the index changes.

        A new file has no earlier version. Git compares only changed files to find a copy, because
        a search of all files is too slow here.
        """
        named = set(paths)
        records = self._staged_records("--no-renames")
        if any(record.status == "A" and record.path in named for record in records):
            records = self._staged_records("-M", "-C", "-l1000")
        moved = _moved_files(records)
        changes = {}
        for record in records:
            if record.path not in named:
                continue
            if record.status in "RC":
                changes[record.path] = record
            elif record.status == "A":
                # A small file that loses its header in a move is not similar for Git.
                source = moved.get(record.path.split("/")[-1])
                if source:
                    changes[record.path] = source
            elif record.status in "MT" and record.old_blob != record.new_blob:
                # A change of only the mode is not a change of the content.
                changes[record.path] = record
        return changes

    def files_in_head(self, paths: Iterable[str]) -> dict[str, str]:
        """Return the blob of each named file that is in the last commit."""
        paths = list(paths)
        if not paths:
            return {}
        files = {}
        for entry in _fields(self._git("ls-tree", "-z", "--full-tree", "HEAD", "--", *paths)):
            information, _, path = entry.partition("\t")
            files[path] = information.split(" ")[2]
        return files

    def changed_files(self, paths: Sequence[str]) -> dict[str, bool]:
        """Return the tracked files that are different from the last commit.

        The value is true when the index and the work tree have different changes. Each path must
        be a file on the disk.
        """
        if not paths:
            return {}
        staged = {record.path for record in self._staged_records("--no-renames")}
        index: dict[str, str] = {}
        for entry in _fields(self._git("ls-files", "--stage", "-z", "--", *paths)):
            information, _, path = entry.partition("\t")
            # A file with a conflict has more than one entry, and no entry is its content.
            index[path] = "" if path in index else information.split(" ")[1]
        tracked = [path for path in paths if path in index]
        if not tracked:
            return {}
        # Git applies its filters, for example for line terminators, before it finds the identifier.
        identifiers = self._git("hash-object", "--", *tracked).decode().split()
        is_same = {path: index[path] == value for path, value in zip(tracked, identifiers)}
        return {
            path: path in staged and not is_same[path]
            for path in tracked
            if path in staged or not is_same[path]
        }

    def blobs(self, identifiers: Iterable[str]) -> dict[str, bytes]:
        """Return the content of each blob."""
        identifiers = list(identifiers)
        if not identifiers:
            return {}
        output = self._git("cat-file", "--batch", stdin="\n".join(identifiers).encode() + b"\n")
        blobs = {}
        position = 0
        for identifier in identifiers:
            line_end = output.index(b"\n", position)
            size = output[position:line_end].split(b" ")[-1]
            if not size.isdigit():
                raise GitError(f"cannot read the object {identifier}")
            start, end = line_end + 1, line_end + 1 + int(size)
            blobs[identifier] = output[start:end]
            position = end + 1
        return blobs

    def attributes(self, paths: Iterable[str]) -> dict[str, dict[str, str]]:
        """Return the attributes `filter` and `linguist-generated` of each path."""
        stdin = b"".join(os.fsencode(path) + b"\0" for path in paths)
        if not stdin:
            return {}
        fields = _fields(
            self._git("check-attr", "-z", "--stdin", "filter", "linguist-generated", stdin=stdin)
        )
        attributes: dict[str, dict[str, str]] = {}
        for path, name, value in zip(fields[0::3], fields[1::3], fields[2::3]):
            attributes.setdefault(path, {})[name] = value
        return attributes

    def lifetime(self, path: str, revision: str = "HEAD") -> Lifetime | None:
        """Return the first commit and the last commit of a path, or None if there is no commit."""
        options = ("--format=%h %ad", "--date=format:%Y")
        output = self._git("rev-list", *options, revision, "--", path).decode()
        # Before each formatted line, Git prints a line with the word `commit`.
        commits = [line.split(" ") for line in output.splitlines()[1::2]]
        if not commits:
            return None
        years = [int(year) for _, year in commits]
        return Lifetime(
            path=path,
            first_commit=commits[-1][0],
            first_year=years[-1],
            last_commit=commits[0][0],
            last_year=years[0],
            has_sequence=years == sorted(years, reverse=True),
        )

    def earlier_path(self, commit: str, path: str) -> str | None:
        """Return the path of the source, if a commit renamed or copied a file.

        In a partial clone, Git finds only a rename with no change. A different search gets the
        content of many files from the remote.
        """
        similarity, statuses = ("-M100%", "R") if self.is_partial else ("-M", "RC")
        # With `--follow`, Git compares one file with each file of the parent.
        options = ("-r", "--raw", "--no-abbrev", "-z", similarity, "--follow")
        result = self._run(["diff-tree", *options, f"{commit}^1", commit, "--", path])
        if result.returncode:
            # The first commit of a repository or of a shallow clone has no parent.
            return None
        for record in _records(result.stdout):
            if record.status in statuses and record.path == path:
                return record.old_path
        if self.is_partial:
            return None
        # A file that gets a new format in a move is frequently not similar for Git.
        options = ("-r", "--raw", "--no-abbrev", "-z", "--no-renames", "--diff-filter=D")
        deleted = _records(self._git("diff-tree", *options, f"{commit}^1", commit))
        source = _moved_files(deleted).get(path.split("/")[-1])
        return source.path if source else None

    def commit(self) -> str:
        """Return the commit of `HEAD`."""
        return self._git("rev-parse", "HEAD").decode().strip()

    def blob_at(self, revision: str, path: str) -> bytes:
        """Return the content of a file in a revision."""
        return self._git("cat-file", "blob", f"{revision}:{path}")

    @functools.cached_property
    def is_shallow(self) -> bool:
        return self._git("rev-parse", "--is-shallow-repository").strip() == b"true"

    @functools.cached_property
    def is_partial(self) -> bool:
        """Tell if a remote supplies objects that are not in the clone."""
        result = self._run(["config", "--get-regexp", r"^remote\..*\.promisor$"])
        return b" true" in result.stdout
