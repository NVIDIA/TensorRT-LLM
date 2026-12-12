#!/usr/bin/env python3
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
"""Tests for CBTS coverage artifact selection and architecture DB merging."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from unittest import mock

import pytest
from click.testing import CliRunner, Result

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.selection import artifact
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database

pytestmark = pytest.mark.cpu_only


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=120,
    ).stdout.strip()


class CoverageArtifactTest(unittest.TestCase):
    def test_prepare_rejects_print_selection(self) -> None:
        runner = CliRunner()
        result = runner.invoke(artifact.main, ["--prepare", "out", "--print-selection"])
        self.assertNotEqual(result.exit_code, 0, result.output)
        self.assertIn("exactly one of", result.output)

    def test_patch_apply_status_detects_clean_and_conflicting_diffs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            _git(repo, "init")
            _git(repo, "config", "user.email", "cbts@example.com")
            _git(repo, "config", "user.name", "CBTS Test")
            source = repo / "source.py"
            waives = repo / "waives.txt"
            source.write_text("first\nbase\nlast\n")
            waives.write_text("base\n")
            _git(repo, "add", "source.py", "waives.txt")
            _git(repo, "commit", "-m", "base")
            base = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "-b", "pr")
            source.write_text("first\npr\nlast\n")
            waives.write_text("pr\n")
            _git(repo, "commit", "-am", "pr")
            head = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "-b", "db-clean", base)
            (repo / "other.py").write_text("coverage revision\n")
            _git(repo, "add", "other.py")
            _git(repo, "commit", "-m", "non-conflicting db")
            clean_db = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "-b", "db-conflict", base)
            source.write_text("first\ndb\nlast\n")
            _git(repo, "commit", "-am", "conflicting db")
            conflicting_db = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "-b", "db-irrelevant-conflict", base)
            waives.write_text("db\n")
            _git(repo, "commit", "-am", "conflicting non-residual file")
            irrelevant_conflict_db = _git(repo, "rev-parse", "HEAD")
            _git(repo, "checkout", "pr")

            checkout = Path(temp_dir) / "checkout"
            _git(repo, "clone", "--depth=1", repo.as_uri(), str(checkout))
            with (
                mock.patch.dict(os.environ, {artifact.COVERAGE_GIT_REPO_ENV: repo.as_uri()}),
                mock.patch.object(artifact, "_run_git", wraps=artifact._run_git) as run_git,
            ):
                self.assertEqual(
                    artifact._patch_apply_status(base, head, clean_db, checkout), "clean"
                )
                fetches = [
                    call.args[0] for call in run_git.call_args_list if call.args[0][0] == "fetch"
                ]
                self.assertIn("HEAD:refs/heads/cbts-pr-head", fetches[0])
                self.assertEqual(fetches[1][-3:], [repo.as_uri(), base, clean_db])

            # The mirror job sends only objects absent from the shallow PR head.
            producer = Path(temp_dir) / "producer.git"
            _git(repo, "init", "--bare", str(producer))
            _git(producer, "fetch", "--depth=1", repo.as_uri(), head, base, clean_db)
            head_objects = set(
                _git(producer, "rev-list", "--objects", "--no-object-names", head).splitlines()
            )
            coverage_objects = _git(
                producer, "rev-list", "--objects", "--no-object-names", base, clean_db
            ).splitlines()
            pack = Path(temp_dir) / "cbts-revisions.pack"
            with pack.open("wb") as output:
                subprocess.run(
                    ["git", "pack-objects", "--stdout"],
                    cwd=producer,
                    input="".join(
                        f"{oid}\n" for oid in coverage_objects if oid not in head_objects
                    ).encode(),
                    stdout=output,
                    check=True,
                    timeout=120,
                )
            with mock.patch.object(artifact, "_fetch_git", wraps=artifact._fetch_git) as fetch:
                self.assertEqual(
                    artifact._patch_apply_status(
                        base, head, clean_db, checkout, revision_pack=pack
                    ),
                    "clean",
                )
                self.assertEqual(
                    artifact._patch_apply_status(
                        base, head, conflicting_db, checkout, revision_pack=pack
                    ),
                    "unknown",
                )
                self.assertEqual(
                    [call.args[-1] for call in fetch.call_args_list], ["PR head", "PR head"]
                )

            self.assertEqual(
                artifact._patch_apply_status(base, head, conflicting_db, checkout, str(repo)),
                "conflict",
            )
            self.assertEqual(
                artifact._patch_apply_status(
                    base,
                    head,
                    irrelevant_conflict_db,
                    checkout,
                    str(repo),
                    ["source.py"],
                ),
                "clean",
            )
            self.assertEqual(
                artifact._patch_apply_status(
                    base,
                    head,
                    irrelevant_conflict_db,
                    checkout,
                    str(repo),
                    ["waives.txt"],
                ),
                "conflict",
            )
            with mock.patch.object(artifact, "_fetch_git", side_effect=[True, False]):
                self.assertEqual(
                    artifact._patch_apply_status(base, head, clean_db, checkout, str(repo)),
                    "unknown",
                )

    def test_resolve_pin_cli_prints_upload_plan(self) -> None:
        plan = {
            "status": "ready",
            "build": 42,
            "commit": "a" * 40,
            "base_commit": "c" * 40,
            "pin_upload_required": True,
        }
        with (
            mock.patch.object(artifact, "merge_base", return_value="c" * 40),
            mock.patch.object(artifact, "resolve_pin", return_value=plan) as resolve_pin,
        ):
            result = CliRunner().invoke(
                artifact.main,
                [
                    "--resolve-pin",
                    "cbts_db_pin.json",
                    "--pr-number",
                    "18802",
                    "--pr-head",
                    "b" * 40,
                ],
            )

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output), plan)
        resolve_pin.assert_called_once_with(
            "cbts_db_pin.json",
            "18802",
            "b" * 40,
            "c" * 40,
        )

    def test_resolve_build_prints_metadata_without_residual_paths(self) -> None:
        selection = {
            "build": 42,
            "commit": "coverage-commit",
            "base_commit": "pr-base",
        }
        with (
            mock.patch.object(artifact, "merge_base", return_value="pr-base"),
            mock.patch.object(artifact, "select_tarball", return_value=selection),
        ):
            result = CliRunner().invoke(artifact.main, ["--resolve-build", "--pr-head", "pr-head"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output), selection)

    def test_prepare_uses_explicit_pinned_build(self) -> None:
        selection = {
            "url": "final-url",
            "urls": ["final-url"],
            "build": 42,
            "commit": "coverage-commit",
            "base_commit": "pr-base",
            "drift": 2,
            "drift_status": "behind",
            "lag": 5,
        }
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            mock.patch.object(artifact, "merge_base", return_value="pr-base"),
            mock.patch.object(artifact, "select_build", return_value=selection) as select_build,
            mock.patch.object(artifact, "select_tarball") as select_latest,
            mock.patch.object(artifact, "_patch_apply_status", return_value="conflict"),
        ):
            ready = artifact.prepare(
                temp_dir,
                "pr-head",
                ["tensorrt_llm/source.py"],
                build=42,
                expected_commit="coverage-commit",
            )

        self.assertIsNotNone(ready)
        assert ready is not None
        self.assertIsNone(ready["path"])
        select_build.assert_called_once_with(
            42,
            "pr-base",
            expected_commit="coverage-commit",
        )
        select_latest.assert_not_called()

    def test_prepare_cli_passes_the_pinned_base_and_revision_pack(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = Path(temp_dir) / "residual.json"
            paths.write_text('["source.py"]')
            pack = Path(temp_dir) / "cbts-revisions.pack"
            arguments = [
                "--prepare",
                "out",
                "--paths-json",
                str(paths),
                "--pr-head",
                "a" * 40,
                "--build",
                "42",
                "--expected-commit",
                "b" * 40,
                "--pr-base",
                "c" * 40,
                "--revision-pack",
                str(pack),
            ]
            with mock.patch.object(artifact, "prepare", return_value={"path": "db"}) as prepare:
                result = CliRunner().invoke(artifact.main, arguments)
                self.assertEqual(result.exit_code, 0, result.output)
                prepare.assert_called_once_with(
                    "out",
                    "a" * 40,
                    ["source.py"],
                    build=42,
                    expected_commit="b" * 40,
                    pr_base_commit="c" * 40,
                    revision_pack=pack,
                )


# build_info.txt, the coverage archives, and the pins are read with
# jenkins/scripts/fetch_build_artifact.sh, which is tested in
# tests/unittest/scripts/test_fetch_build_artifact.py. These tests check how artifact.py runs it
# and what it makes of each exit status.
def _build_info_path(build: int) -> str:
    return f"{artifact.ARTIFACT_BASE}/{build}/{artifact.BUILD_INFO_NAME}"


def _archive_path(build: int, name: str) -> str:
    """The legacy path of one of a build's coverage archives."""
    return f"{artifact.ARTIFACT_BASE}/{build}/cbts-coverage/{name}"


# A read is a helper call's arguments before <dest-file>, as _HelperStub.reads lists them.
def _exists_read(build: int, name: str) -> tuple[str, ...]:
    return ("--exists", _archive_path(build, name))


def _archive_read(build: int, name: str) -> tuple[str, ...]:
    return (_archive_path(build, name),)


def _build_info_read(build: int) -> tuple[str, ...]:
    return (_build_info_path(build),)


_BUILD = 88
_COMMIT = "a" * 40
_BUILD_INFO = f"commit={_COMMIT}\nbranch=main\ndate=2026-10-16 00:00:00 UTC\n"
_ARTIFACT_PATH = _build_info_path(_BUILD)
_LAYOUT_PATH = f"llm-artifacts/LLM/main/L0_PostMerge/{_BUILD}/{artifact.BUILD_INFO_NAME}"
_ARCHIVE = artifact.FULL_TARBALL_NAME
_PR_NUMBER = "18802"
_PR_HEAD = "b" * 40
# The folder Jenkins uploads a new pin of the PR head to, and the read of the pin in it.
_PIN_TARGET = f"{artifact.PIN_BASE}/{_PR_NUMBER}/{_PR_HEAD}/"
_PIN_READ = (f"{_PIN_TARGET}{artifact.PIN_NAME}",)
_CREDENTIAL_ID = "aws-artifactory-credentials"
_HELPER_ENVIRONMENT = ("ARTIFACTORY_NETRC", "ARTIFACTORY_CREDENTIAL_ID")
_STUB_URL_BASE = "https://artifacts.example/artifactory"

# Stands in for fetch_build_artifact.sh. It records its arguments and the environment it sees,
# writes to stderr, and exits with the status set for its read, or else HELPER_STUB_STATUS. On 0,
# --exists prints "<url> <sha1>" with the URL HELPER_STUB_URL_BASE/<artifact-path>; a download
# writes to stdout in any case, and on 0 writes <dest-file>: a copy of the file set for the
# artifact path in HELPER_STUB_FILES, or else HELPER_STUB_CONTENT.
_HELPER_STUB = r"""
import json
import os
import shutil
import sys

args = sys.argv[1:]
with open(os.environ["HELPER_STUB_LOG"], "a", encoding="utf-8") as log:
    names = json.loads(os.environ["HELPER_STUB_ENV"])
    log.write(
        json.dumps({"args": args, "env": {name: os.environ.get(name) for name in names}}) + "\n"
    )
exists = args[0] == "--exists"
read = " ".join(args if exists else args[:1])
status = json.loads(os.environ["HELPER_STUB_STATUSES"]).get(
    read, int(os.environ["HELPER_STUB_STATUS"])
)
if exists:
    if status == 0:
        print(f"{os.environ['HELPER_STUB_URL_BASE']}/{args[1]}", "0" * 40)
else:
    print("helper stdout")
    if status == 0:
        source = json.loads(os.environ["HELPER_STUB_FILES"]).get(args[0])
        if source:
            shutil.copyfile(source, args[1])
        else:
            with open(args[1], "w", encoding="utf-8") as dest:
                dest.write(os.environ["HELPER_STUB_CONTENT"])
print("helper stderr", file=sys.stderr)
sys.exit(status)
"""


class _HelperStub:
    """Replaces the read helper that artifact.py runs, and records each call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._log = tmp_path / "helper_calls.jsonl"
        stub_script = tmp_path / "helper_stub.py"
        stub_script.write_text(_HELPER_STUB, encoding="utf-8")
        helper = tmp_path / "fetch_build_artifact.sh"
        helper.write_text(
            f'exec {shlex.quote(sys.executable)} -I -S {shlex.quote(str(stub_script))} "$@"\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(artifact, "_FETCH_BUILD_ARTIFACT", helper)
        monkeypatch.setenv("HELPER_STUB_LOG", str(self._log))
        monkeypatch.setenv("HELPER_STUB_ENV", json.dumps(_HELPER_ENVIRONMENT))
        monkeypatch.setenv("HELPER_STUB_CONTENT", _BUILD_INFO)
        monkeypatch.setenv("HELPER_STUB_URL_BASE", _STUB_URL_BASE)
        monkeypatch.setenv("HELPER_STUB_STATUSES", "{}")
        monkeypatch.setenv("HELPER_STUB_FILES", "{}")
        monkeypatch.setenv("ARTIFACTORY_NETRC", str(tmp_path / "artifactory-netrc"))
        monkeypatch.setenv("ARTIFACTORY_CREDENTIAL_ID", _CREDENTIAL_ID)
        self._monkeypatch = monkeypatch
        self._statuses: dict[str, int] = {}
        self._files: dict[str, str] = {}
        self.exits_with(0)

    def exits_with(self, status: int, *read: str) -> None:
        """Exit with `status` from `read`, or without `read` from every read not given one."""
        if read:
            self._statuses[" ".join(read)] = status
            self._monkeypatch.setenv("HELPER_STUB_STATUSES", json.dumps(self._statuses))
        else:
            self._monkeypatch.setenv("HELPER_STUB_STATUS", str(status))

    def serves(self, artifact_path: str, source: Path) -> None:
        """Download `artifact_path` as a copy of `source`."""
        self._files[artifact_path] = str(source)
        self._monkeypatch.setenv("HELPER_STUB_FILES", json.dumps(self._files))

    @staticmethod
    def url(artifact_path: str) -> str:
        """The URL that --exists prints for `artifact_path`."""
        return f"{_STUB_URL_BASE}/{artifact_path}"

    @property
    def calls(self) -> list[dict]:
        if not self._log.exists():
            return []
        return [json.loads(line) for line in self._log.read_text(encoding="utf-8").splitlines()]

    @property
    def reads(self) -> list[tuple[str, ...]]:
        """Each call's arguments before <dest-file>."""
        return [
            tuple(call["args"] if call["args"][0] == "--exists" else call["args"][:1])
            for call in self.calls
        ]


@pytest.fixture
def helper_stub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _HelperStub:
    return _HelperStub(monkeypatch, tmp_path)


def test_build_commit_reads_build_info_through_the_helper(
    helper_stub: _HelperStub, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert artifact.build_commit(_BUILD) == _COMMIT

    [call] = helper_stub.calls
    artifact_path, dest = call["args"]
    assert artifact_path == _ARTIFACT_PATH
    assert Path(dest).name == artifact.BUILD_INFO_NAME
    # A temporary file, removed once read.
    assert not Path(dest).parent.exists()
    assert call["env"] == {
        "ARTIFACTORY_NETRC": str(tmp_path / "artifactory-netrc"),
        "ARTIFACTORY_CREDENTIAL_ID": _CREDENTIAL_ID,
    }
    captured = capfd.readouterr()
    # stdout carries the command's JSON, so the helper's stdout is dropped; its stderr is the
    # job log's record that the file was served, or of why it could not be.
    assert captured.out == ""
    assert "helper stderr" in captured.err


def test_build_commit_returns_none_when_build_info_is_absent(
    helper_stub: _HelperStub,
) -> None:
    helper_stub.exits_with(2)

    assert artifact.build_commit(_BUILD) is None
    assert len(helper_stub.calls) == 1


def test_build_commit_returns_none_when_the_transfer_fails(
    helper_stub: _HelperStub, capfd: pytest.CaptureFixture[str]
) -> None:
    helper_stub.exits_with(4)

    assert artifact.build_commit(_BUILD) is None
    # One call: the helper retries transient failures itself.
    assert len(helper_stub.calls) == 1
    errors = capfd.readouterr().err.splitlines()
    assert any(
        line.startswith("[artifact] ") and _ARTIFACT_PATH in line and "exit status 4" in line
        for line in errors
    )


@pytest.mark.parametrize(
    ("status", "error"),
    (
        (3, artifact.ArtifactAuthError),
        (64, artifact.ArtifactError),
        (127, artifact.ArtifactError),
    ),
    ids=("rejected", "usage-error", "other"),
)
def test_build_commit_raises_on_helper_failures(
    helper_stub: _HelperStub, status: int, error: type[artifact.ArtifactError]
) -> None:
    helper_stub.exits_with(status)

    with pytest.raises(artifact.ArtifactError) as raised:
        artifact.build_commit(_BUILD)

    assert type(raised.value) is error
    assert _ARTIFACT_PATH in str(raised.value)
    assert f"exit status {status}" in str(raised.value)
    # One call: the helper retries transient failures itself.
    assert len(helper_stub.calls) == 1


def test_build_commit_reports_a_helper_that_cannot_start(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    empty_dir = tmp_path / "empty-path"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))

    with pytest.raises(artifact.ArtifactError) as raised:
        artifact.build_commit(_BUILD)

    assert type(raised.value) is artifact.ArtifactError
    assert _ARTIFACT_PATH in str(raised.value)
    assert helper_stub.calls == []


def test_coverage_archive_location_returns_the_url_that_exists_printed(
    helper_stub: _HelperStub, capfd: pytest.CaptureFixture[str]
) -> None:
    url = artifact._coverage_archive_location(_BUILD, _ARCHIVE)

    assert url == helper_stub.url(_archive_path(_BUILD, _ARCHIVE))
    assert helper_stub.reads == [_exists_read(_BUILD, _ARCHIVE)]
    captured = capfd.readouterr()
    # The "<url> <sha1>" line is read, not passed on to the command's stdout.
    assert captured.out == ""
    assert "helper stderr" in captured.err


def test_download_coverage_archive_writes_it_into_dest_dir(
    helper_stub: _HelperStub, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    dest_dir = tmp_path / "downloads"
    dest_dir.mkdir()

    tarball = artifact._download_coverage_archive(_BUILD, _ARCHIVE, dest_dir)

    assert tarball == dest_dir / _ARCHIVE
    assert tarball.read_text(encoding="utf-8") == _BUILD_INFO
    [call] = helper_stub.calls
    assert call["args"] == [_archive_path(_BUILD, _ARCHIVE), str(dest_dir / _ARCHIVE)]
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "helper stderr" in captured.err


def _locate_archive(dest_dir: Path) -> Optional[str]:
    return artifact._coverage_archive_location(_BUILD, _ARCHIVE)


def _download_archive(dest_dir: Path) -> Optional[Path]:
    return artifact._download_coverage_archive(_BUILD, _ARCHIVE, dest_dir)


_COVERAGE_ARCHIVE_READS = pytest.mark.parametrize(
    "read", (_locate_archive, _download_archive), ids=("exists", "download")
)


@_COVERAGE_ARCHIVE_READS
def test_coverage_archive_reads_return_none_when_the_archive_is_absent(
    helper_stub: _HelperStub, tmp_path: Path, read: Callable[[Path], object]
) -> None:
    helper_stub.exits_with(2)

    assert read(tmp_path) is None
    assert len(helper_stub.calls) == 1


@pytest.mark.parametrize(
    ("status", "error"),
    (
        (3, artifact.ArtifactAuthError),
        (4, artifact.ArtifactTransferError),
        (64, artifact.ArtifactError),
        (127, artifact.ArtifactError),
    ),
    ids=("rejected", "transfer-failed", "usage-error", "other"),
)
@_COVERAGE_ARCHIVE_READS
def test_coverage_archive_reads_raise_on_helper_failures(
    helper_stub: _HelperStub,
    tmp_path: Path,
    read: Callable[[Path], object],
    status: int,
    error: type[artifact.ArtifactError],
) -> None:
    helper_stub.exits_with(status)

    with pytest.raises(artifact.ArtifactError) as raised:
        read(tmp_path)

    assert type(raised.value) is error
    assert _archive_path(_BUILD, _ARCHIVE) in str(raised.value)
    assert f"exit status {status}" in str(raised.value)
    # One call: the helper retries transient failures itself.
    assert len(helper_stub.calls) == 1


@_COVERAGE_ARCHIVE_READS
def test_coverage_archive_reads_report_a_helper_that_cannot_start(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    read: Callable[[Path], object],
) -> None:
    empty_dir = tmp_path / "empty-path"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))

    with pytest.raises(artifact.ArtifactError) as raised:
        read(tmp_path)

    assert type(raised.value) is artifact.ArtifactError
    assert _archive_path(_BUILD, _ARCHIVE) in str(raised.value)
    assert helper_stub.calls == []


def test_coverage_archive_location_rejects_output_other_than_a_url_and_a_sha1(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stub then prints "not a url/<artifact-path> <sha1>".
    monkeypatch.setenv("HELPER_STUB_URL_BASE", "not a url")

    with pytest.raises(artifact.ArtifactError) as raised:
        artifact._coverage_archive_location(_BUILD, _ARCHIVE)

    assert type(raised.value) is artifact.ArtifactError
    assert _archive_path(_BUILD, _ARCHIVE) in str(raised.value)


@pytest.mark.parametrize(
    "read",
    (_exists_read(_BUILD, _ARCHIVE), _build_info_read(_BUILD)),
    ids=("coverage-archive", "build-info"),
)
@pytest.mark.parametrize("status", (3, 4, 64), ids=("rejected", "transfer-failed", "usage-error"))
def test_main_reports_helper_failures_and_exits_1(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    read: tuple[str, ...],
) -> None:
    helper_stub.exits_with(status, *read)
    monkeypatch.setattr(artifact, "merge_base", lambda head: "c" * 40)

    result = CliRunner().invoke(
        artifact.main,
        ["--resolve-build", "--pr-head", "b" * 40, "--build", str(_BUILD)],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    errors = [line for line in result.stderr.splitlines() if line.startswith("[artifact] ")]
    assert any(read[-1] in line and f"exit status {status}" in line for line in errors)


def _set_newest_build(monkeypatch: pytest.MonkeyPatch, newest: int) -> None:
    """Make `newest` the latest build, where the probe starts."""
    monkeypatch.setattr(artifact, "latest_build_number", lambda jenkins_base: newest)


def _measure_topology_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the compare API without the network: every build is at the PR base."""
    monkeypatch.setattr(artifact, "drift", lambda commit, base: (0, "identical"))
    monkeypatch.setattr(artifact, "compare_distance", lambda commit: 0)


def _check_compatibility_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the PR base, and find every selection compatible, without the network or Git."""
    monkeypatch.setattr(artifact, "merge_base", lambda head: "c" * 40)
    monkeypatch.setattr(
        artifact,
        "_patch_apply_status",
        lambda base, head, db_commit, relevant_paths=None, revision_pack=None: "clean",
    )


def test_select_build_resolves_explicit_pinned_build(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(artifact, "drift", lambda commit, base: (3, "behind"))
    monkeypatch.setattr(artifact, "compare_distance", lambda commit: 7)

    selected = artifact.select_build(_BUILD, "pr-base")

    assert selected is not None
    assert selected["build"] == _BUILD
    assert selected["commit"] == _COMMIT
    assert selected["base_commit"] == "pr-base"
    assert selected["drift"] == 3
    assert selected["urls"] == [
        helper_stub.url(_archive_path(_BUILD, name)) for name in (_ARCHIVE,)
    ]
    assert selected["url"] == selected["urls"][0]
    assert "paths" not in selected
    assert helper_stub.reads == [_exists_read(_BUILD, _ARCHIVE), _build_info_read(_BUILD)]


def test_select_build_rejects_changed_pinned_commit(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    drift = mock.Mock()
    monkeypatch.setattr(artifact, "drift", drift)

    assert artifact.select_build(_BUILD, "pr-base", expected_commit="b" * 40) is None
    drift.assert_not_called()


@pytest.mark.parametrize(
    ("status", "message"),
    ((2, "final coverage report is absent"), (4, "coverage archive unreadable")),
    ids=("absent", "transfer-failed"),
)
def test_select_build_declines_when_an_archive_of_the_pinned_build_cannot_be_read(
    helper_stub: _HelperStub, capfd: pytest.CaptureFixture[str], status: int, message: str
) -> None:
    helper_stub.exits_with(status, *_exists_read(_BUILD, _ARCHIVE))

    assert artifact.select_build(_BUILD, "pr-base") is None

    # The pinned build has no older candidate, and its build_info.txt is not read.
    assert helper_stub.reads == [_exists_read(_BUILD, _ARCHIVE)]
    assert f"[artifact] pinned build {_BUILD}: {message}" in capfd.readouterr().err.splitlines()


def test_select_build_raises_when_an_archive_read_is_rejected(
    helper_stub: _HelperStub,
) -> None:
    helper_stub.exits_with(3)

    with pytest.raises(artifact.ArtifactAuthError):
        artifact.select_build(_BUILD, "pr-base")

    assert len(helper_stub.calls) == 1


def test_accepts_artifact_collected_at_pr_base(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_newest_build(monkeypatch, 7)
    monkeypatch.setattr(artifact, "drift", lambda commit, base: (0, "identical"))
    monkeypatch.setattr(artifact, "compare_distance", lambda commit: 4)

    selected = artifact.select_tarball(_COMMIT, max_probe=1)

    assert selected is not None
    assert selected["drift"] == 0
    assert selected["drift_status"] == "identical"


def test_probe_selection_keeps_the_urls_that_exists_printed(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    _set_newest_build(monkeypatch, _BUILD)
    _measure_topology_offline(monkeypatch)

    selected = artifact.select_tarball("c" * 40, max_probe=1)

    assert selected is not None
    assert selected["urls"] == [
        helper_stub.url(_archive_path(_BUILD, name)) for name in (_ARCHIVE,)
    ]
    assert selected["url"] == selected["urls"][0]
    assert "paths" not in selected
    assert helper_stub.reads == [_exists_read(_BUILD, _ARCHIVE), _build_info_read(_BUILD)]
    assert capfd.readouterr().out == ""


def test_probe_skips_early_only_build(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper_stub.exits_with(2, *_exists_read(3, _ARCHIVE))
    # Both early archives exist under the stub's default success response.
    # Selection must skip this build without querying either archive.
    _set_newest_build(monkeypatch, 3)
    _measure_topology_offline(monkeypatch)
    selected = artifact.select_tarball("c" * 40, max_probe=3)
    assert selected is not None
    assert selected["build"] == 2
    assert helper_stub.reads == [
        _exists_read(3, _ARCHIVE),
        _exists_read(2, _ARCHIVE),
        _build_info_read(2),
    ]


def test_probe_selects_an_older_build_when_an_archive_read_fails(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    helper_stub.exits_with(4, *_exists_read(3, _ARCHIVE))
    _set_newest_build(monkeypatch, 3)
    _measure_topology_offline(monkeypatch)

    selected = artifact.select_tarball("c" * 40, max_probe=3)

    assert selected is not None
    assert selected["build"] == 2
    assert selected["commit"] == _COMMIT
    assert helper_stub.reads == [
        _exists_read(3, _ARCHIVE),
        _exists_read(2, _ARCHIVE),
        _build_info_read(2),
    ]
    errors = capfd.readouterr().err.splitlines()
    assert "[artifact] build 3: coverage archive unreadable; skipped" in errors
    assert any(
        line.startswith("[artifact] ")
        and _archive_path(3, _ARCHIVE) in line
        and "exit status 4" in line
        for line in errors
    )


def test_probe_reads_each_build_once_and_declines_while_every_transfer_fails(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # How an outage of artifactory.nvidia.com looks to the probe: every read fails in transfer.
    helper_stub.exits_with(4)
    _set_newest_build(monkeypatch, 3)

    assert artifact.select_tarball("c" * 40, max_probe=3) is None

    # A build is skipped once its first coverage archive cannot be read.
    assert helper_stub.reads == [_exists_read(build, _ARCHIVE) for build in (3, 2, 1)]
    errors = capfd.readouterr().err
    for build in (3, 2, 1):
        assert f"[artifact] build {build}: coverage archive unreadable; skipped" in errors
    assert (
        "[artifact] no final coverage report with a known commit in the last 3 builds "
        "(3 skipped: coverage archive unreadable)"
    ) in errors


def test_probe_reports_how_many_builds_it_skipped_for_each_reason(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    helper_stub.exits_with(4, *_exists_read(4, _ARCHIVE))
    helper_stub.exits_with(4, *_build_info_read(3))
    helper_stub.exits_with(2, *_exists_read(2, _ARCHIVE))
    helper_stub.exits_with(4, *_build_info_read(1))
    _set_newest_build(monkeypatch, 4)

    assert artifact.select_tarball("c" * 40, max_probe=4) is None

    assert helper_stub.reads == [
        _exists_read(4, _ARCHIVE),
        _exists_read(3, _ARCHIVE),
        _build_info_read(3),
        _exists_read(2, _ARCHIVE),
        _exists_read(1, _ARCHIVE),
        _build_info_read(1),
    ]
    errors = capfd.readouterr().err
    assert "[artifact] build 4: coverage archive unreadable; skipped" in errors
    assert "[artifact] build 3: commit unknown; skipped" in errors
    assert "[artifact] build 2:" not in errors
    assert "[artifact] build 1: commit unknown; skipped" in errors
    assert (
        "[artifact] no final coverage report with a known commit in the last 4 builds "
        "(1 skipped: coverage archive unreadable; 2 skipped: commit unknown)"
    ) in errors


def test_probe_selects_an_older_build_when_one_transfer_fails(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper_stub.exits_with(4, *_build_info_read(3))
    _set_newest_build(monkeypatch, 3)
    _measure_topology_offline(monkeypatch)

    selected = artifact.select_tarball("c" * 40, max_probe=3)

    assert selected is not None
    assert selected["build"] == 2
    assert selected["commit"] == _COMMIT


@pytest.mark.parametrize(
    ("rejected", "reads"),
    (
        (
            _exists_read(3, _ARCHIVE),
            [_exists_read(3, _ARCHIVE)],
        ),
        (
            _build_info_read(3),
            [_exists_read(3, _ARCHIVE), _build_info_read(3)],
        ),
    ),
    ids=("coverage-archive", "build-info"),
)
def test_probe_stops_when_a_read_is_rejected(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    rejected: tuple[str, ...],
    reads: list[tuple[str, ...]],
) -> None:
    helper_stub.exits_with(3, *rejected)
    _set_newest_build(monkeypatch, 3)

    with pytest.raises(artifact.ArtifactAuthError):
        artifact.select_tarball("c" * 40, max_probe=3)

    # Every other build's read would be rejected the same way.
    assert helper_stub.reads == reads


_PIN = {
    "version": artifact.PIN_VERSION,
    "pr_number": _PR_NUMBER,
    "pr_head": _PR_HEAD,
    "coverage_db_build": 42,
    "coverage_db_commit": _COMMIT,
}


@pytest.fixture
def no_direct_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test in which artifact.py requests a URL itself: a pin is read with the helper."""

    def get(url: str, headers: Optional[dict] = None) -> None:
        raise AssertionError(f"{url} was requested without the read helper")

    monkeypatch.setattr(artifact, "_get", get)


def _hold_pin(helper_stub: _HelperStub, tmp_path: Path, content: bytes) -> None:
    """Make `content` the pin that the helper downloads for the PR head."""
    held = tmp_path / "held_pin.json"
    held.write_bytes(content)
    helper_stub.serves(*_PIN_READ, held)


def _resolve_pin(pin_path: Path) -> dict:
    return artifact.resolve_pin(str(pin_path), _PR_NUMBER, _PR_HEAD, "pr-base")


def _declined_pin_plan(reason: str) -> dict:
    return {
        "status": "declined",
        "compatibility": "unknown",
        "decline_reason": f"coverage tier declined: {reason}",
        "pin_upload_required": False,
    }


@pytest.mark.usefixtures("no_direct_requests")
def test_resolve_pin_reuses_the_pin_read_through_the_helper(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    _hold_pin(helper_stub, tmp_path, json.dumps(_PIN).encode())
    select_latest = mock.Mock()
    monkeypatch.setattr(artifact, "select_tarball", select_latest)
    pin_path = tmp_path / artifact.PIN_NAME

    plan = _resolve_pin(pin_path)

    assert plan == {
        "status": "ready",
        "build": 42,
        "commit": _COMMIT,
        "base_commit": "pr-base",
        "pin_upload_required": False,
    }
    [call] = helper_stub.calls
    artifact_path, dest = call["args"]
    assert artifact_path == f"{artifact.PIN_BASE}/{_PR_NUMBER}/{_PR_HEAD}/{artifact.PIN_NAME}"
    assert Path(dest).name == artifact.PIN_NAME
    # A temporary file, removed once read; no pin is written for Jenkins to upload.
    assert not Path(dest).parent.exists()
    assert not pin_path.exists()
    select_latest.assert_not_called()
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "helper stderr" in captured.err


@pytest.mark.usefixtures("no_direct_requests")
def test_resolve_pin_creates_file_for_jenkins_upload_when_the_pin_is_absent(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    helper_stub.exits_with(2, *_PIN_READ)
    monkeypatch.setattr(
        artifact, "select_tarball", lambda pr_base_commit: {"build": 42, "commit": _COMMIT}
    )
    pin_path = tmp_path / artifact.PIN_NAME

    plan = _resolve_pin(pin_path)

    assert json.loads(pin_path.read_text()) == _PIN
    assert plan == {
        "status": "ready",
        "build": 42,
        "commit": _COMMIT,
        "base_commit": "pr-base",
        "pin_upload_required": True,
        "pin_path": str(pin_path),
        "pin_target": _PIN_TARGET,
    }
    assert helper_stub.reads == [_PIN_READ]


@pytest.mark.usefixtures("no_direct_requests")
@pytest.mark.parametrize(
    "content",
    (
        b"",
        b"{}",
        b"not JSON",
        b"\xff",
        json.dumps({**_PIN, "pr_head": "c" * 40}).encode(),
    ),
    ids=("empty", "no-fields", "not-json", "not-utf-8", "another-head"),
)
def test_resolve_pin_declines_an_invalid_pin(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes
) -> None:
    _hold_pin(helper_stub, tmp_path, content)
    select_latest = mock.Mock()
    monkeypatch.setattr(artifact, "select_tarball", select_latest)
    pin_path = tmp_path / artifact.PIN_NAME

    assert _resolve_pin(pin_path) == _declined_pin_plan("invalid coverage DB pin")

    # The pin that the PR head has is not replaced.
    assert helper_stub.reads == [_PIN_READ]
    select_latest.assert_not_called()
    assert not pin_path.exists()


@pytest.mark.usefixtures("no_direct_requests")
def test_resolve_pin_declines_when_the_pin_transfer_fails(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    helper_stub.exits_with(4, *_PIN_READ)
    select_latest = mock.Mock()
    monkeypatch.setattr(artifact, "select_tarball", select_latest)
    pin_path = tmp_path / artifact.PIN_NAME

    assert _resolve_pin(pin_path) == _declined_pin_plan("coverage DB pin query failed")

    # One call: the helper retries transient failures itself. Whether the PR head has a pin is
    # unknown, so none is created.
    assert helper_stub.reads == [_PIN_READ]
    select_latest.assert_not_called()
    assert not pin_path.exists()
    errors = capfd.readouterr().err.splitlines()
    assert any(
        line.startswith("[artifact] ") and _PIN_READ[0] in line and "exit status 4" in line
        for line in errors
    )


@pytest.mark.usefixtures("no_direct_requests")
@pytest.mark.parametrize(
    ("status", "error"),
    (
        (3, artifact.ArtifactAuthError),
        (64, artifact.ArtifactError),
        (127, artifact.ArtifactError),
    ),
    ids=("rejected", "usage-error", "other"),
)
def test_resolve_pin_raises_on_other_helper_failures(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
    error: type[artifact.ArtifactError],
) -> None:
    helper_stub.exits_with(status, *_PIN_READ)
    select_latest = mock.Mock()
    monkeypatch.setattr(artifact, "select_tarball", select_latest)
    pin_path = tmp_path / artifact.PIN_NAME

    with pytest.raises(artifact.ArtifactError) as raised:
        _resolve_pin(pin_path)

    assert type(raised.value) is error
    assert _PIN_READ[0] in str(raised.value)
    assert f"exit status {status}" in str(raised.value)
    assert helper_stub.reads == [_PIN_READ]
    select_latest.assert_not_called()
    assert not pin_path.exists()


def _resolve_pin_on_the_command_line(pin_path: Path) -> Result:
    """Run --resolve-pin as L0_MergeRequest does for a PR head."""
    return CliRunner().invoke(
        artifact.main,
        ["--resolve-pin", str(pin_path), "--pr-number", _PR_NUMBER, "--pr-head", _PR_HEAD],
        catch_exceptions=False,
    )


# The pin's read is the command's first helper call. When the pin is absent, the probe of the
# recent builds follows it.
@pytest.mark.usefixtures("no_direct_requests")
@pytest.mark.parametrize(
    ("pin_status", "reads"),
    (
        (3, [_PIN_READ]),
        (2, [_PIN_READ, _exists_read(3, _ARCHIVE)]),
    ),
    ids=("pin", "coverage-archive"),
)
def test_resolve_pin_exits_1_when_a_read_is_rejected(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pin_status: int,
    reads: list[tuple[str, ...]],
) -> None:
    helper_stub.exits_with(3)
    helper_stub.exits_with(pin_status, *_PIN_READ)
    _set_newest_build(monkeypatch, 3)
    monkeypatch.setattr(artifact, "merge_base", lambda head: "c" * 40)
    pin_path = tmp_path / artifact.PIN_NAME

    result = _resolve_pin_on_the_command_line(pin_path)

    # L0_MergeRequest declines the coverage tier when the command prints no plan.
    assert result.exit_code == 1
    assert result.stdout == ""
    # Every later read would be rejected the same way.
    assert helper_stub.reads == reads
    errors = [line for line in result.stderr.splitlines() if line.startswith("[artifact] ")]
    assert any(reads[-1][-1] in line and "exit status 3" in line for line in errors)
    assert not pin_path.exists()


@pytest.mark.usefixtures("no_direct_requests")
@pytest.mark.parametrize(
    ("pin_status", "reads", "reason"),
    (
        (4, [_PIN_READ], "coverage DB pin query failed"),
        (
            2,
            [_PIN_READ, *(_exists_read(build, _ARCHIVE) for build in (3, 2, 1))],
            "coverage DB could not be resolved",
        ),
    ),
    ids=("pin", "coverage-archives"),
)
def test_resolve_pin_prints_a_declined_plan_when_every_transfer_fails(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pin_status: int,
    reads: list[tuple[str, ...]],
    reason: str,
) -> None:
    helper_stub.exits_with(4)
    helper_stub.exits_with(pin_status, *_PIN_READ)
    _set_newest_build(monkeypatch, 3)
    monkeypatch.setattr(artifact, "merge_base", lambda head: "c" * 40)
    pin_path = tmp_path / artifact.PIN_NAME

    result = _resolve_pin_on_the_command_line(pin_path)

    # L0_MergeRequest declines the coverage tier on this plan, as it does when the command exits 1.
    assert result.exit_code == 0
    assert json.loads(result.stdout) == _declined_pin_plan(reason)
    assert helper_stub.reads == reads
    assert not pin_path.exists()


def _write_coverage_archives(directory: Path) -> dict[str, Path]:
    """Write one final report holding coverage from both CPU architectures."""
    directory.mkdir()
    databases = []
    for stage, test, source in (
        ("A10-PyTorch-1", "A10-PyTorch-1/test_x86.py::test_one", "x86.py"),
        ("GH200-PyTorch-1", "GH200-PyTorch-1/test_sbsa.py::test_two", "sbsa.py"),
    ):
        db = directory / f"{stage}.sqlite"
        write_leaf_database(
            db,
            stage=stage,
            process_uid=f"{stage}/coordinator",
            touches={test: {(f"/workspace/tensorrt_llm/{source}", "run")}},
            outcomes={test: "passed"},
        )
        databases.append(db)
    merged = directory / artifact.DB_NAME
    merge_databases(databases, merged).close()
    archive = directory / _ARCHIVE
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(merged, arcname=artifact.DB_NAME)
    return {_ARCHIVE: archive}


# The tests in the archives that _write_coverage_archives writes.
_ARCHIVED_TESTS = {
    "A10-PyTorch-1/test_x86.py::test_one",
    "GH200-PyTorch-1/test_sbsa.py::test_two",
}


def _tests_in(db: str) -> set[str]:
    connection = sqlite3.connect(db)
    try:
        return {row[0] for row in connection.execute("SELECT DISTINCT test FROM touch_rows")}
    finally:
        connection.close()


def test_prepare_reads_final_report_with_multi_gpu_coverage(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / artifact.DB_NAME
    stage = "H100-4_GPUs-PyTorch-1"
    test = f"{stage}/test_multi.py::test_one"
    write_leaf_database(
        source,
        stage=stage,
        process_uid=f"{stage}/coordinator",
        touches={test: {("tensorrt_llm/example.py", "run")}},
        outcomes={test: "passed"},
    )
    archive = tmp_path / _ARCHIVE
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname=artifact.DB_NAME)
    helper_stub.serves(_archive_path(_BUILD, _ARCHIVE), archive)
    _set_newest_build(monkeypatch, _BUILD)
    _measure_topology_offline(monkeypatch)
    _check_compatibility_offline(monkeypatch)
    ready = artifact.prepare(str(tmp_path / "out"), _PR_HEAD, ["tensorrt_llm/example.py"])
    assert ready is not None
    assert _tests_in(ready["path"]) == {test}
    assert Path(ready["path"]).read_bytes() == source.read_bytes()
    assert helper_stub.reads == [
        _exists_read(_BUILD, _ARCHIVE),
        _build_info_read(_BUILD),
        _archive_read(_BUILD, _ARCHIVE),
    ]
    meta = json.loads(Path(ready["meta"]).read_text())
    assert meta["urls"] == [helper_stub.url(_archive_path(_BUILD, _ARCHIVE))]


def test_prepare_preserves_final_report_architectures(
    helper_stub: _HelperStub, tmp_path: Path
) -> None:
    archives = _write_coverage_archives(tmp_path / "archives")
    path = _archive_path(42, _ARCHIVE)
    helper_stub.serves(path, archives[_ARCHIVE])
    selection = {
        "url": helper_stub.url(path),
        "urls": [helper_stub.url(path)],
        "build": 42,
        "commit": "coverage-commit",
        "lag": 5,
        "base_commit": "pr-base",
        "drift": 2,
        "drift_status": "ahead",
    }
    output_dir = tmp_path / "prepared"

    with (
        mock.patch.object(artifact, "merge_base", return_value="pr-base"),
        mock.patch.object(artifact, "select_tarball", return_value=selection) as select,
        mock.patch.object(artifact, "_patch_apply_status", return_value="clean") as apply,
    ):
        ready = artifact.prepare(str(output_dir), "pr-head", ["tensorrt_llm/source.py"])

    assert ready is not None
    select.assert_called_once_with("pr-base")
    apply.assert_called_once_with(
        "pr-base",
        "pr-head",
        "coverage-commit",
        relevant_paths=["tensorrt_llm/source.py"],
        revision_pack=None,
    )
    # Each archive is downloaded with the helper, by its legacy path, into a temporary directory
    # under the output directory.
    downloads = [call["args"] for call in helper_stub.calls]
    assert [download_path for download_path, _ in downloads] == [path]
    dest = Path(downloads[0][1])
    assert dest.name == _ARCHIVE
    assert dest.parent.parent == output_dir
    assert not dest.parent.exists()
    assert _tests_in(ready["path"]) == _ARCHIVED_TESTS
    assert json.loads(Path(ready["meta"]).read_text()) == selection


@pytest.mark.parametrize("has_db", [False, True], ids=["missing-db", "invalid-db"])
def test_prepare_rejects_invalid_final_report(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, has_db: bool
) -> None:
    source = tmp_path / artifact.DB_NAME
    source.write_bytes(b"invalid database")
    archive = tmp_path / _ARCHIVE
    with tarfile.open(archive, "w:gz") as tar:
        if has_db:
            tar.add(source, arcname=artifact.DB_NAME)
    helper_stub.serves(_archive_path(_BUILD, _ARCHIVE), archive)
    _set_newest_build(monkeypatch, _BUILD)
    _measure_topology_offline(monkeypatch)
    _check_compatibility_offline(monkeypatch)
    output_dir = tmp_path / "out"
    assert artifact.prepare(str(output_dir), _PR_HEAD, ["tensorrt_llm/source.py"]) is None
    assert not (output_dir / artifact.DB_NAME).exists()


def _end_a_download_of_the_newest_build(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int
) -> None:
    """Serve complete builds 3 and 2, and end build 3's final report download with `status`."""
    archives = _write_coverage_archives(tmp_path / "archives")
    for build in (3, 2):
        helper_stub.serves(_archive_path(build, _ARCHIVE), archives[_ARCHIVE])
    helper_stub.exits_with(status, *_archive_read(3, _ARCHIVE))
    _set_newest_build(monkeypatch, 3)
    _measure_topology_offline(monkeypatch)
    _check_compatibility_offline(monkeypatch)


def test_prepare_declines_when_a_probed_download_fails(
    helper_stub: _HelperStub,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    _end_a_download_of_the_newest_build(helper_stub, monkeypatch, tmp_path, 4)

    ready = artifact.prepare(str(tmp_path / "cbts_cov"), "b" * 40, ["tensorrt_llm/source.py"])

    assert ready is None
    # Build 3 is selected, and nothing is asked about build 2, though it is complete.
    assert helper_stub.reads == [
        _exists_read(3, _ARCHIVE),
        _build_info_read(3),
        _archive_read(3, _ARCHIVE),
    ]
    errors = capfd.readouterr().err.splitlines()
    assert any(_archive_path(3, _ARCHIVE) in line and "exit status 4" in line for line in errors)
    assert "[artifact] build 3: coverage archive unreadable" in errors


def test_prepare_stops_when_a_probed_download_is_rejected(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _end_a_download_of_the_newest_build(helper_stub, monkeypatch, tmp_path, 3)

    with pytest.raises(artifact.ArtifactAuthError):
        artifact.prepare(str(tmp_path / "cbts_cov"), "b" * 40, ["tensorrt_llm/source.py"])

    assert helper_stub.reads[-1] == _archive_read(3, _ARCHIVE)


def _prepare_pinned_build(tmp_path: Path) -> tuple[Path, object]:
    """Run --prepare as L0_MergeRequest does once the PR head has a pin; (its DIR, the result)."""
    paths_json = tmp_path / "cbts_coverage_residual.json"
    paths_json.write_text(json.dumps(["tensorrt_llm/source.py"]))
    prepare_dir = tmp_path / "cbts_cov"
    result = CliRunner().invoke(
        artifact.main,
        [
            "--prepare",
            str(prepare_dir),
            "--paths-json",
            str(paths_json),
            "--pr-head",
            "b" * 40,
            "--build",
            str(_BUILD),
            "--expected-commit",
            _COMMIT,
        ],
        catch_exceptions=False,
    )
    return prepare_dir, result


def test_prepare_of_the_pinned_build_exits_1_when_its_transfer_fails(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The call L0_MergeRequest makes once the PR head has a pin: only the pinned build is read.
    helper_stub.exits_with(4)
    monkeypatch.setattr(artifact, "merge_base", lambda head: "c" * 40)

    prepare_dir, result = _prepare_pinned_build(tmp_path)

    assert result.exit_code == 1
    assert result.stdout == ""
    assert len(helper_stub.calls) == 1
    errors = result.stderr.splitlines()
    assert any(
        _archive_path(_BUILD, _ARCHIVE) in line and "exit status 4" in line for line in errors
    )
    assert f"[artifact] pinned build {_BUILD}: coverage archive unreadable" in errors
    assert not (prepare_dir / artifact.META_NAME).exists()


def test_prepare_of_the_pinned_build_exits_1_when_its_download_fails(
    helper_stub: _HelperStub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    helper_stub.exits_with(4, *_archive_read(_BUILD, _ARCHIVE))
    _measure_topology_offline(monkeypatch)
    _check_compatibility_offline(monkeypatch)

    def latest_build_number(jenkins_base: str) -> int:
        raise AssertionError("a pinned build has no older candidate to probe")

    monkeypatch.setattr(artifact, "latest_build_number", latest_build_number)

    _, result = _prepare_pinned_build(tmp_path)

    assert result.exit_code == 1
    assert result.stdout == ""
    assert helper_stub.reads == [
        _exists_read(_BUILD, _ARCHIVE),
        _build_info_read(_BUILD),
        _archive_read(_BUILD, _ARCHIVE),
    ]
    errors = result.stderr.splitlines()
    assert any(
        _archive_path(_BUILD, _ARCHIVE) in line and "exit status 4" in line for line in errors
    )
    assert f"[artifact] pinned build {_BUILD}: coverage archive unreadable" in errors


class _ArtifactHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = self.server.routes.get(self.path)
        self.send_response(404 if body is None else 200)
        payload = b'{"errors": [{"status": 404}]}' if body is None else body
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        """Keep access logs out of the test output."""


class _ArtifactServer(ThreadingHTTPServer):
    """A loopback Artifactory stand-in that answers GETs from a path map, and 404 otherwise."""

    daemon_threads = True

    def __init__(self, host: str, routes: dict[str, bytes]) -> None:
        super().__init__((host, 0), _ArtifactHandler)
        self.routes = routes

    def base_url(self, repo: str) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/artifactory/{repo}"


class _LoopbackArtifactory:
    """A loopback Artifactory stand-in with the repository that the real helper reads."""

    _REPO = "sw-tensorrt-llm-generic-local"

    def __init__(self, server: _ArtifactServer) -> None:
        self._server = server
        self.base_url = server.base_url(self._REPO)

    def publish(self, layout_path: str, content: bytes) -> None:
        """Put a file in the repository, with the SHA-1 that its storage API reports."""
        sha1 = hashlib.sha1(content, usedforsecurity=False).hexdigest()
        storage_info = json.dumps({"checksums": {"sha1": sha1}}).encode()
        self._server.routes[f"/artifactory/api/storage/{self._REPO}/{layout_path}"] = storage_info
        self._server.routes[f"/artifactory/{self._REPO}/{layout_path}"] = content

    def url(self, layout_path: str) -> str:
        """The URL of a file in the repository, which the helper prints for --exists."""
        return f"{self.base_url}/{layout_path}"


@pytest.fixture
def loopback_artifactory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[_LoopbackArtifactory]:
    server = _ArtifactServer("127.0.0.1", {})
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    netrc = tmp_path / "artifactory-netrc"
    netrc.write_text("machine 127.0.0.1 login ci-reader password reader-token-value\n")
    netrc.chmod(0o600)
    for name in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)
    artifactory = _LoopbackArtifactory(server)
    monkeypatch.setenv("LLM_ARTIFACTS_AWS_URL", artifactory.base_url)
    monkeypatch.setenv("ARTIFACTORY_NETRC", str(netrc))
    monkeypatch.setenv("ARTIFACTORY_CREDENTIAL_ID", _CREDENTIAL_ID)
    try:
        yield artifactory
    finally:
        server.shutdown()
        server.server_close()


def test_build_commit_reads_build_info_with_the_real_helper(
    loopback_artifactory: _LoopbackArtifactory, capfd: pytest.CaptureFixture[str]
) -> None:
    loopback_artifactory.publish(_LAYOUT_PATH, _BUILD_INFO.encode())

    assert artifact.build_commit(_BUILD) == _COMMIT

    captured = capfd.readouterr()
    assert captured.out == ""
    assert f"fetch_build_artifact: served-by=aws path={_LAYOUT_PATH}" in captured.err
    assert "reader-token-value" not in captured.err


def test_prepare_reads_the_archive_with_the_real_helper(
    loopback_artifactory: _LoopbackArtifactory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    archives = _write_coverage_archives(tmp_path / "archives")
    final_layout = f"llm-artifacts/LLM/main/L0_PostMerge/{_BUILD}/cbts-coverage/{_ARCHIVE}"
    loopback_artifactory.publish(_LAYOUT_PATH, _BUILD_INFO.encode())
    loopback_artifactory.publish(final_layout, archives[_ARCHIVE].read_bytes())
    _set_newest_build(monkeypatch, _BUILD)
    _measure_topology_offline(monkeypatch)
    _check_compatibility_offline(monkeypatch)

    ready = artifact.prepare(str(tmp_path / "cbts_cov"), "b" * 40, ["tensorrt_llm/source.py"])

    assert ready is not None
    assert _tests_in(ready["path"]) == _ARCHIVED_TESTS
    meta = json.loads(Path(ready["meta"]).read_text())
    assert meta["urls"] == [
        loopback_artifactory.url(final_layout),
    ]
    assert "paths" not in meta
    captured = capfd.readouterr()
    assert captured.out == ""
    assert f"fetch_build_artifact: served-by=aws path={_LAYOUT_PATH}" in captured.err
    assert f"fetch_build_artifact: served-by=aws path={final_layout}" in captured.err
    assert "reader-token-value" not in captured.err


@pytest.mark.parametrize("failure", ["timeout", "exit"])
def test_fetch_failure_reports_progress_without_url_credentials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: str
) -> None:
    source = "https://reader:secret-token@mirror.example/repo.git?token=query-secret"
    stderr = f"fatal: unable to access '{source}': connection reset".encode()
    if failure == "timeout":
        response = mock.patch.object(
            artifact.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("git", 120, stderr=stderr),
        )
    else:
        response = mock.patch.object(
            artifact.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["git"], 128, b"", stderr),
        )
    with response as run:
        assert not artifact._fetch_git(tmp_path, source, ["a" * 40], "base/coverage revisions")
    assert run.call_args.kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
    log = capsys.readouterr().err
    assert "base/coverage revisions from mirror.example" in log
    assert "connection reset" in log
    assert "fetch base/coverage revisions failed after" in log
    assert ("timed out after 120s" if failure == "timeout" else "exited 128") in log
    assert "secret-token" not in log
    assert "query-secret" not in log


if __name__ == "__main__":
    unittest.main()
