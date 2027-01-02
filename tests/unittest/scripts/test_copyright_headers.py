# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the copyright header check in ``scripts/copyright_headers``."""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

__extra_import_path__ = ["~/scripts"]

from copyright_headers import apache, check, header, policy
from copyright_headers.__main__ import main

pytestmark = pytest.mark.cpu_only

REPO = Path(__file__).resolve().parents[3]
EXCEPTIONS = "scripts/copyright_headers/exceptions.json"
NOW = datetime(2026, 6, 15, tzinfo=timezone.utc)
APACHE = "SPDX-License-Identifier: Apache-2.0"
MIT = "SPDX-License-Identifier: MIT"
GPL = "SPDX-License-Identifier: GPL-2.0-only"
BSD_TEXT = "Redistribution and use in source form, with or without\nmodification, are permitted."
BSD_SENTENCE = "Licensed under the terms of the BSD license"
TWO_LICENSES = "Licensed under both the BSD license and the GPLv2"
EXAMPLE = "Copyright 2024 Example"
NEW = ("--fix", "--new-nvidia", "--year")
EDIT = ("--fix", "--meaningful-edit", "--year")
SINGLE = ("--fix", "--single-year")


def notice(years: int | str) -> str:
    owner = "NVIDIA CORPORATION & AFFILIATES. All rights reserved."
    return f"SPDX-FileCopyrightText: Copyright (c) {years} {owner}"


def comment(*texts: str, mark: str = "#") -> str:
    """Return the lines of the texts as comment lines."""
    lines = "\n".join(texts).split("\n")
    return "".join(f"{mark} {line}".rstrip() + "\n" for line in lines)


def block_comment(*texts: str) -> str:
    return "/*\n" + comment(*texts, mark=" *") + " */\n"


HEADER = comment(notice(2026), APACHE)


class Repository:
    """A temporary Git repository."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def git(self, *arguments: str) -> str:
        command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *arguments]
        result = subprocess.run(
            command, cwd=self.root, check=True, capture_output=True, text=True, timeout=60
        )
        return result.stdout

    def write(self, path: str, content: str | bytes) -> Path:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content.encode() if isinstance(content, str) else content)
        return file

    def commit(self, *options: str) -> None:
        self.git("add", "--all")
        self.git("commit", "--quiet", "--allow-empty", "--message=Test", *options)

    def run(self, *arguments: str) -> tuple[int, str]:
        """Run the command line in this process. Return the exit code and the output."""
        with contextlib.redirect_stdout(io.StringIO()) as output:
            try:
                code = main(list(arguments), NOW)
            except SystemExit as error:
                code = error.code
        return code, output.getvalue()

    def state(self) -> dict[Path, bytes]:
        """Return the bytes of each file. This includes the index."""
        return {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repository:
    # A Git hook that runs these tests sets variables that select a different repository.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.chdir(tmp_path)
    repository = Repository(tmp_path)
    repository.git("init", "--quiet")
    repository.commit()
    return repository


def codes(content: str, now: datetime = NOW) -> list[str]:
    """Return the result codes that the header of a Python file gives."""
    parsed = header.parse(content.encode(), "a.py")
    return [problem.code for problem in check.header_problems(parsed, now)]


def results(output: str) -> list[tuple[str, str, str]]:
    """Return the level, the path, and the code of each result of a check."""
    return re.findall(r"^(failure|excepted|advisory) (.+?): ([a-z-]+): .+$", output, re.MULTILINE)


def statuses(output: str) -> list[tuple[str, str]]:
    """Return the status and the path of each file of a fix."""
    return re.findall(r"^(fixed|unchanged|refused) (.+?): .+$", output, re.MULTILINE)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (comment("Copyright (c) 2019-2024, NVIDIA CORPORATION.", "", apache.LICENSE_TEXT), []),
        # A notice can continue on the next line, and the license can start on that line.
        (comment("Copyright (c) 2024 NVIDIA CORPORATION &", f"AFFILIATES. {APACHE}"), []),
        (comment(notice(2024), BSD_TEXT), []),
        # An NVIDIA notice is below the original notice and before the license.
        (comment(EXAMPLE, notice(2026), APACHE), []),
        # Each notice has its own license.
        (comment(EXAMPLE, MIT) + "\n" + HEADER, []),
        # The rules for the years and the approved licenses apply only with an NVIDIA notice.
        (comment("Copyright (c) 2030-present Example", "Apache License 2.0"), []),
        (comment(EXAMPLE, "Boost Software License"), []),
        # The header is not in the first comment block.
        ("### :title Example\n\n" + HEADER, []),
        ("1\n" + HEADER, ["no-header"]),
        (comment(notice(""), APACHE), ["invalid-year"]),
        (comment(notice("2022-2027"), APACHE), ["invalid-year"]),
        (comment(notice(2026), apache.LICENSE_TEXT[:99]), ["no-license-statement"]),
        (comment(notice(2026), "NVIDIA keeps proprietary rights."), ["license-not-approved"]),
        # Each license needs an approval, also next to an approved license of a different owner.
        (comment(EXAMPLE, notice(2026), APACHE, "MIT License", BSD_SENTENCE), []),
        (comment(EXAMPLE, notice(2026), BSD_TEXT, TWO_LICENSES), ["license-not-approved"]),
        (comment(EXAMPLE, notice(2026), "Modified MIT License"), ["license-not-approved"]),
        (comment(notice(2026), APACHE, "GNU General Public", "License"), ["license-not-approved"]),
        # A formatter can wrap an expression. A sentence can start on the line after an identifier.
        (comment(notice(2026), f"{APACHE} OR", "GPL-2.0-only"), ["license-not-approved"]),
        (comment(notice(2026), APACHE, "AND GPL-2.0-only"), ["license-not-approved"]),
        (comment(notice(2026), f"{APACHE} AND", "MIT", "With more text"), []),
        (comment(notice(2026), f"{APACHE}, GPL-2.0-only"), ["license-not-approved"]),
    ],
)
def test_header_gives_the_expected_codes(content: str, expected: list[str]) -> None:
    assert codes(content) == expected


def test_new_year_starts_in_the_first_time_zone() -> None:
    # 10:00 UTC on 31 December is midnight in the time zone UTC+14.
    for hour, expected in ((9, ["invalid-year"]), (10, [])):
        now = datetime(2026, 12, 31, hour, tzinfo=timezone.utc)
        assert codes(comment(notice(2027), APACHE), now) == expected
        assert codes(HEADER, now) == []


def test_mixed_license_file_of_the_repository_passes() -> None:
    path = "cpp/tensorrt_llm/kernels/flashMLA/flash_mla.h"
    parsed = header.parse((REPO / path).read_bytes(), path)
    assert parsed.header_class == "mixed"
    # A later change of the file can give it a year after NOW.
    assert check.header_problems(parsed, datetime(2099, 1, 1, tzinfo=timezone.utc)) == []


def test_check_reports_each_problem_and_changes_nothing(repo: Repository) -> None:
    contents = {
        "no-header": "1\n",
        "no-copyright-notice": comment(APACHE),
        "no-license-statement": comment(notice(2026)),
        "invalid-year": comment(notice("2026-2022"), APACHE),
        "license-conflict": comment(notice(2026), APACHE, MIT),
        "license-not-approved": comment(notice(2026), GPL),
        "header-not-readable": b"# Copyright 2024 Jos\xe9\n",
        "duplicate-year-range": comment(notice("2026-2026"), APACHE),
    }
    for code, content in contents.items():
        repo.write(f"{code} 1.py", content)
    repo.write("valid.py", HEADER)
    repo.write("__init__.py", "")
    repo.write("notes.txt", "1\n")
    repo.git("add", "--all")
    # Some Git commands write a new file time to the index.
    os.utime("valid.py", (1, 1))
    state = repo.state()

    files = [f"{code} 1.py" for code in contents]
    skipped = ["__init__.py", "notes.txt", "deleted.py"]
    exit_code, output = repo.run("--check", "--", *files, "valid.py", *skipped)

    assert exit_code == 1
    assert results(output) == [
        ("advisory" if code == "duplicate-year-range" else "failure", f"{code} 1.py", code)
        for code in contents
    ]
    assert len(re.findall(r"^(?:failure|advisory) .+\n  remedy: ", output, re.M)) == len(files)
    assert "--fix --new-nvidia --year YYYY -- 'no-header 1.py'\n" in output
    assert "--fix --single-year -- 'duplicate-year-range 1.py'\n" in output
    assert output.endswith("checked: 9  failures: 7  excepted: 0  advisories: 1  skipped: 3\n")
    assert repo.state() == state
    assert repo.run("--check", "--", "valid.py")[0] == 0


def test_check_compares_a_changed_file_with_its_earlier_version(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, later = (comment(notice(years), APACHE) for years in (2022, "2022-2026"))
    full, new = (comment(notice(year), "", apache.LICENSE_TEXT) for year in (2022, 2026))
    example = comment(EXAMPLE, "", apache.LICENSE_TEXT)
    bsd = comment(EXAMPLE, "", BSD_TEXT)
    # The earlier path, the earlier header, the new header, and the expected codes.
    cases = {
        "changed.py": ("changed.py", old, old, ["year-reminder"]),
        # NVIDIA can replace the license text of its own files with an identifier.
        "later.py": ("later.py", full, later, []),
        # The check reports the earlier notice, and the author corrects it.
        "typo.py": ("typo.py", old.replace("(c)", "(out)"), later, []),
        "reset.py": ("reset.py", old, HEADER, ["lost-notice"]),
        "kept.py": ("kept.py", bsd, bsd, []),
        "terms.py": ("terms.py", bsd, example, ["lost-notice"]),
        "text.py": ("text.py", example, comment(EXAMPLE, APACHE), ["lost-notice"]),
        "license.py": ("license.py", comment(EXAMPLE, MIT), example, ["lost-notice"]),
        "moved.py": ("old/moved.py", old, old, []),
        "replaced.py": ("old/replaced.py", example, HEADER, ["lost-notice"]),
        "removed.py": ("old/removed.py", old, "", ["no-header", "lost-notice"]),
        # For Git, these two files are similar. But only their license text is the same.
        "new.py": ("old/other.py", full + "1\n", new + "2\n", []),
        # Git finds a copy only when the same commit changes the source file.
        "copy.py": ("changed.py", old, HEADER, ["lost-notice"]),
        "mode.py": ("mode.py", old, None, []),
    }
    # Git finds a move only when most lines stay the same. The check also finds `removed.py`.
    bodies = {path: "".join(f"add('{path}', {n})\n" for n in range(99)) for path in cases}
    bodies |= {"copy.py": bodies["changed.py"], "removed.py": "1\n", "new.py": ""}
    for path, (earlier_path, earlier, _, _) in cases.items():
        repo.write(earlier_path, earlier + bodies[path])
    repo.commit()
    # The end year of a file with no change can be old.
    _, output = repo.run("--check", "--", *(case[0] for case in cases.values()))
    assert results(output) == [("failure", "typo.py", "invalid-year")]
    for path, (earlier_path, _, current, _) in cases.items():
        if current is not None:
            change = "" if path == "moved.py" else "changed\n"
            repo.write(path, current + bodies[path] + change)
        if earlier_path.startswith("old/"):
            repo.root.joinpath(earlier_path).unlink()
    repo.root.joinpath("mode.py").chmod(0o755)
    repo.git("add", "--all")
    trace = repo.root / ".git/trace"
    monkeypatch.setenv("GIT_TRACE", str(trace))

    code, output = repo.run("--check", "--", *cases)

    assert code == 1
    for path, (*_, expected) in cases.items():
        assert [name for _, other, name in results(output) if other == path] == expected, path
    assert "--fix --meaningful-edit --year YYYY -- changed.py\n" in output
    assert f'these parts of old/replaced.py: "{EXAMPLE}"' in output
    assert "  remedy: Put the header of old/removed.py back.\n" in output
    # A routine check does not read the history.
    commands = trace.read_text()
    assert "diff-index" in commands
    assert not re.search(r"\b(blame|log|rev-list)\b", commands)


def test_hook_command_runs_in_a_new_process(repo: Repository) -> None:
    configuration = (REPO / ".pre-commit-config.yaml").read_text()
    hook = re.search(r"id: copyright-headers\n(?:.*\n)*? +entry: python (.+)\n", configuration)
    repo.write("a.py", "1\n")
    repo.root.joinpath("scripts").symlink_to(REPO / "scripts", target_is_directory=True)
    # Each of these variables of a shell can hide the directory `scripts` from Python.
    variables = {"PYTHONPATH": str(REPO / "tests/unittest"), "PYTHONSAFEPATH": "1"}
    result = subprocess.run(
        [sys.executable, *hook[1].split(), "a.py"],
        env={**os.environ, **variables},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (result.returncode, result.stderr) == (0, "")
    assert results(result.stdout) == [("failure", "a.py", "no-header")]


def test_scan_counts_each_tracked_file(repo: Repository) -> None:
    repo.write(".pre-commit-config.yaml", "exclude: ^excluded/\n")
    repo.write("excluded/a.py", "1\n")
    repo.write("valid.py", comment(notice(2020), APACHE))
    repo.write("no_header.py", "1\n")
    repo.write("mixed.cu", block_comment(EXAMPLE, notice(2026), f"{APACHE} AND MIT"))
    repo.write("__init__.py", "")
    repo.commit()
    state = repo.state()

    code, output = repo.run("--scan", "--format", "json")

    report = json.loads(output)
    assert code == 1
    assert report["counts"] == {
        "by_format": {"c": {".cu": 1}, "python": {".py": 4}, "unsupported": {".yaml": 1}},
        "by_owner_pattern": {"mixed": 1, "none": 1, "nvidia-apache": 1},
        "by_license": {"Apache-2.0": 1, "Apache-2.0 AND MIT": 1, "none": 1},
        "by_exclusion_reason": {"empty-file": 1, "global-exclusion": 1, "unsupported-format": 1},
        "unresolved": {"no-header": 1},
    }
    # The scan gives no reminder for the old year of `valid.py`.
    assert [result["path"] for result in report["results"]] == ["no_header.py"]
    assert report["unsupported_files"] == [".pre-commit-config.yaml"]
    assert "  nvidia-apache: 1\n" in repo.run("--scan")[1]
    assert repo.state() == state


def test_exception_permits_one_code_on_one_path(repo: Repository) -> None:
    record = {"path": "a.py", "code": "no-header", "reason": "Test", "review": "#1"}
    records = [record, record | {"path": "b.py", "code": "invalid-year"}]
    repo.write(EXCEPTIONS, json.dumps({"exceptions": records}))
    for path in ("a.py", "b.py", "c.py"):
        repo.write(path, "1\n")
    repo.git("add", "--all")

    assert repo.run("--check", "--", "a.py")[0] == 0
    code, output = repo.run("--check", "--", "a.py", "b.py", "c.py")
    assert code == 1
    assert results(output) == [
        ("excepted", "a.py", "no-header"),
        ("failure", "b.py", "no-header"),
        ("advisory", "b.py", "unused-exception"),
        ("failure", "c.py", "no-header"),
    ]
    report = json.loads(repo.run("--scan", "--format", "json")[1])
    assert report["unused_exceptions"] == records[1:]
    # A record must name one file, a failure code, a reason, and a review.
    for error in ({"path": "*.py"}, {"code": "year-reminder"}, {"reason": ""}, {"review": "Yes"}):
        repo.write(EXCEPTIONS, json.dumps({"exceptions": [record | error]}))
        assert repo.run("--check", "--advisory", "--", "a.py")[0] == 2


def test_advisory_mode_changes_only_the_exit_code(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.write("a.py", "1\n")
    repo.git("add", "--all")
    for command in (["--check", "--", "a.py"], ["--scan"]):
        code, output = repo.run(*command)
        assert code == 1
        assert repo.run("--advisory", *command) == (0, output)
    # A Git error does not prevent a commit.
    monkeypatch.setenv("GIT_DIR", "missing")
    assert repo.run("--check", "--advisory", "--", "a.py")[0] == 0
    assert repo.run("--check", "--", "a.py")[0] == 2


LOCK = """schema_version: 1
vendors:
  example:
    destination: vendored
    include:
    - '**/*.py'
"""


def test_fix_refuses_each_protected_file(repo: Repository) -> None:
    repo.write(".gitattributes", "lfs.py filter=lfs\ngenerated.py linguist-generated\n")
    repo.write(".pre-commit-config.yaml", "exclude: ^excluded/\n")
    repo.write("3rdparty/vendor_sources.lock.yaml", LOCK)
    repo.write("binary.py", "1\n\0")
    repo.write("real/a.py", "1\n")
    repo.root.joinpath("link.py").symlink_to("real/a.py")
    repo.root.joinpath("linked").symlink_to("real", target_is_directory=True)
    special = f"{policy.SPECIAL_LICENSE_DIRECTORIES[0]}/a.h"
    # The check examines these files. pre-commit applies its key `exclude` before the check.
    checked = ["excluded/a.py", "module/a.py", "vendored/a/b/c.py"]
    for path in [special, "lfs.py", "generated.py", "notes.md", *checked]:
        repo.write(path, "1\n")
    repo.git("add", "3rdparty")
    # An index entry with this mode makes `module` a submodule.
    repo.git("update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},module")
    files = [special, "lfs.py", "generated.py", "binary.py", "link.py", "linked/a.py", "notes.md"]
    state = repo.state()

    code, output = repo.run(*NEW, "2026", "--", *files, *checked)

    assert (code, statuses(output)) == (1, [("refused", path) for path in [*files, *checked]])
    assert repo.state() == state
    _, output = repo.run("--check", "--", *files, *checked)
    assert results(output) == [("failure", path, "no-header") for path in checked]


def test_policy_agrees_with_the_files_of_the_repository() -> None:
    text = (REPO / "LICENSE").read_text().split("These licenses are available", 1)[0]
    directories = re.findall(r"^- (\S+)$", text, re.MULTILINE)
    assert list(policy.SPECIAL_LICENSE_DIRECTORIES) == directories

    configuration = (REPO / ".pre-commit-config.yaml").read_text()
    assert policy.read_global_exclusion(configuration).search("triton_kernels/matmul.py")
    hook = re.search(r"id: check-cpp-licenses\n(?:.*\n)*? +files: \^cpp/\((.+?)\)/", configuration)
    assert policy.FULL_TEXT_DIRECTORIES == tuple(f"cpp/{name}" for name in hook[1].split("|"))

    lock = "3rdparty/vendor_sources.lock.yaml"
    trees = policy.read_vendor_trees((REPO / lock).read_text(), lock)
    assert trees and all((REPO / tree.destination).is_dir() for tree in trees)

    check.read_exceptions((REPO / EXCEPTIONS).read_text())


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("a.py", "# Adapted from Example.\n1\n"),
        ("a.py", '"""Text\n\nCopied from https://example.com/a\n"""\n'),
        ("a.py", f'"""{EXAMPLE}"""\n'),
        ("a.h", f"#pragma once\n// {EXAMPLE}\n"),
        ("triton_backend/a.py", "1\n"),
    ],
)
def test_file_with_an_unclear_owner_gets_no_nvidia_header(
    repo: Repository, path: str, content: str
) -> None:
    file = repo.write(path, content)
    code, output = repo.run("--check", "--", path)
    assert (code, results(output)) == (1, [("failure", path, "no-header")])
    assert "--fix" not in output
    code, output = repo.run(*NEW, "2026", "--", path)
    assert (code, statuses(output)) == (1, [("refused", path)])
    assert file.read_text() == content


NEEDS_REVIEW = [
    comment(EXAMPLE, APACHE),
    comment(EXAMPLE, notice("2025-2025"), APACHE),
    comment(notice("2025-2025"), APACHE, MIT),
    comment(notice("2025-2025"), GPL),
    comment(notice("2025-2025"), APACHE, BSD_TEXT),
    comment(APACHE),
]


@pytest.mark.parametrize(
    ("command", "contents"),
    [
        ((*NEW, "2026"), [*NEEDS_REVIEW, comment(notice(2025), APACHE)]),
        ((*EDIT, "2026"), [*NEEDS_REVIEW, comment(notice(2025), notice(2025), APACHE), "1\n"]),
        # The year is before the end year, or it is after the current year.
        ((*EDIT, "2023"), [comment(notice("2020-2024"), APACHE)]),
        ((*EDIT, "2027"), [comment(notice("2020-2024"), APACHE)]),
        (SINGLE, NEEDS_REVIEW),
    ],
)
def test_fix_refuses_a_header_that_it_cannot_change(
    repo: Repository, command: tuple[str, ...], contents: list[str]
) -> None:
    files = {f"{number}.py": content for number, content in enumerate(contents)}
    for path, content in files.items():
        repo.write(path, content)
    state = repo.state()
    code, output = repo.run(*command, "--", *files)
    assert (code, statuses(output)) == (1, [("refused", path) for path in files])
    assert output.count("Get a review") >= sum(content in NEEDS_REVIEW for content in contents)
    assert repo.state() == state


def test_fix_refuses_a_partially_staged_file(repo: Repository) -> None:
    old = comment(notice(2022), APACHE)
    repo.write("a.py", old)
    repo.commit()
    repo.write("a.py", old + "1\n")
    repo.git("add", "--all")
    file = repo.write("a.py", old + "2\n")
    code, output = repo.run(*EDIT, "2026", "--", "a.py")
    assert (code, statuses(output)) == (1, [("refused", "a.py")])
    assert file.read_text() == old + "2\n"
    repo.git("add", "--all")
    assert repo.run(*EDIT, "2026", "--", "a.py")[0] == 0


def test_new_file_fix_adds_the_approved_header(repo: Repository) -> None:
    shebang_and_encoding = b"#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n"
    # The hook `cmake-format` does not change this form.
    cmake_header = comment(
        "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.",
        f"All rights reserved. {APACHE}",
    )
    # The C++ license check needs the full license text in `cpp/include`.
    full_c_header = block_comment(notice(2026), APACHE, "", apache.LICENSE_TEXT)
    # The bytes before the new header, the new header, and the bytes after it.
    cases = {
        "a.py": (b"", HEADER, b"x = 'Copyright (c) 2020 Example'\n"),
        "prefix.py": (b"\xef\xbb\xbf" + shebang_and_encoding, HEADER, b"# Text\n1"),
        "tool": (b"#!/bin/bash\r\n", HEADER, b"ls\r\n"),
        "CMakeLists.txt": (b"", cmake_header, b"project(a)\n"),
        "sub/CMakeLists.txt": (b"", cmake_header, b"project(a)\n"),
        "a.cu": (b"", block_comment(notice(2026), APACHE), b"// Text\nint x;\n"),
        "cpp/include/a.h": (b"", full_c_header, b"int x;\n"),
        # Docker reads this comment only at the top of the file.
        "Dockerfile.a": (b"# syntax=a\n", HEADER, b"FROM a\n"),
        "a.bat": (b"@echo off\r\n", HEADER.replace("#", "@REM"), b"cd a\r\n"),
    }
    expected = {}
    for path, (prefix, text, code) in cases.items():
        repo.write(path, prefix + code).chmod(0o755)
        terminator = b"\r\n" if b"\r\n" in prefix else b"\n"
        expected[path] = prefix + (text + "\n").encode().replace(b"\n", terminator) + code
    other = repo.write("other.py", "1\n")

    # A second run does not change the files.
    for status in ("fixed", "unchanged"):
        code, output = repo.run(*NEW, "2026", "--", *cases)
        assert (code, statuses(output)) == (0, [(status, path) for path in cases])
        assert ("  git add -- a.py prefix.py " in output) == (status == "fixed")
        for path, content in expected.items():
            file = repo.root / path
            assert (file.read_bytes(), file.stat().st_mode & 0o777) == (content, 0o755)
    assert other.read_text() == "1\n"
    assert repo.git("ls-files") == ""
    assert repo.run("--check", "--", *cases)[0] == 0
    checker = [sys.executable, str(REPO / "scripts/check_cpp_licenses.py"), "--root=cpp", "include"]
    result = subprocess.run(checker, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_new_header_of_a_committed_file_needs_two_years(repo: Repository) -> None:
    repo.write("a.py", "1\n")
    repo.write("b.py", comment(EXAMPLE, MIT) + "b\n")
    repo.write("old/c.py", comment(EXAMPLE, MIT) + "c\n")
    repo.commit()
    file = repo.write("a.py", "2\n")
    code, output = repo.run("--check", "--", "a.py")
    assert code == 1
    assert "--history -- a.py\n" in output
    code, output = repo.run(*NEW, "2023", "--", "a.py")
    assert (code, statuses(output)) == (1, [("refused", "a.py")])
    assert file.read_text() == "2\n"
    two_years = (*NEW, "2023", "--last-year", "2025", "--")
    assert repo.run(*two_years, "a.py")[0] == 0
    assert file.read_text() == comment(notice("2023-2025"), APACHE) + "\n2\n"
    # The fix does not replace the header of an earlier version.
    repo.git("mv", "old/c.py", "c.py")
    files = [repo.write(f"{name}.py", f"{name}\n") for name in "bc"]
    repo.git("add", "--all")
    code, output = repo.run(*two_years, "b.py", "c.py")
    assert (code, statuses(output)) == (1, [("refused", "b.py"), ("refused", "c.py")])
    assert "old/c.py has a header" in output
    assert [file.read_text() for file in files] == ["b\n", "c\n"]


@pytest.mark.parametrize(
    ("command", "before", "after"),
    [
        ((*EDIT, "2026"), "2022", "2022-2026"),
        ((*EDIT, "2026"), "2020 - 2024", "2020 - 2026"),
        ((*EDIT, "2026"), "2026", "2026"),
        (SINGLE, "2026-2026", "2026"),
        (SINGLE, "2022-2026", "2022-2026"),
    ],
)
def test_year_fixes_change_only_the_years(
    repo: Repository, command: tuple[str, ...], before: str, after: str
) -> None:
    # The license text can have its line breaks at different positions.
    license_text = apache.LICENSE_TEXT.replace("Licensed under ", "Licensed under\n")
    text = comment("Copyright © {} NVIDIA CORPORATION", "", license_text)
    template = f"\ufeff#!/usr/bin/env python3\n{text}x = 'Copyright {{}}'\n".replace("\n", "\r\n")
    file = repo.write("a.py", template.format(before, before))
    file.chmod(0o755)
    # A second run does not change the file.
    for status in ("unchanged" if before == after else "fixed", "unchanged"):
        code, output = repo.run(*command, "--", "a.py")
        assert (code, statuses(output)) == (0, [(status, "a.py")])
        assert file.read_bytes() == template.format(after, before).encode()
        assert file.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("arguments", [["--fix"], NEW[:-1], EDIT[:-1], [*NEW, "26"]])
def test_fix_needs_the_facts_from_the_author(repo: Repository, arguments: list[str]) -> None:
    file = repo.write("a.py", "1\n")
    assert repo.run(*arguments, "--", "a.py")[0] == 2
    assert file.read_text() == "1\n"


def test_history_shows_years_as_evidence(
    repo: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    repo.write("old.py", comment(notice(2019), APACHE) + "1\n")
    repo.commit("--date=2021-05-01T00:00:00Z")
    repo.git("mv", "old.py", "new.py")
    repo.commit("--date=2023-05-01T00:00:00Z")

    code, output = repo.run("--history", "--", "new.py", "not_committed.py")

    assert code == 0
    # The output also gives the identifier of each commit.
    assert re.sub(r" \(\w+\)", "", output).splitlines()[:5] == [
        "new.py: first commit 2023, last commit 2023",
        "  earlier path old.py: first commit 2021, last commit 2021",
        "  caution: the notice starts in 2019, before the first commit. "
        "Use a different record of the years.",
        "not_committed.py: no commits",
        "  caution: Git has no evidence for this file. Use a different record of the years.",
    ]
    clone = tmp_path_factory.mktemp("clone")
    repo.git("clone", "--quiet", "--depth=1", repo.root.as_uri(), str(clone))
    monkeypatch.chdir(clone)
    assert "caution: the clone is shallow" in repo.run("--history", "--", "new.py")[1]
