# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for scripts/check_niql_vendor.py on a copy of the vendored NIQL directory."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
ROOT = Path(__file__).resolve().parents[3]
NIQL = Path("cpp/tensorrt_llm/thop/niql")
# The home and configuration directory of the tests' git and check commands (_env): an empty
# directory of each test's own (_empty_home).
_HOME = Path(os.devnull)


def _vendored_copy(source: Path, destination: Path) -> Path:
    """Copy the checker and the vendored NIQL directory from the tree at ``source``.

    The directory is copied as the check defines it, NIQL_VERSION and the files its manifest lists,
    so another file beside them in ``source``, such as a local build's object, stays behind.
    Returns ``destination``, the copy's root.
    """
    (destination / "scripts").mkdir(parents=True)
    shutil.copy(source / "scripts/check_niql_vendor.py", destination / "scripts")
    lines = (source / NIQL / "NIQL_VERSION").read_text().splitlines()
    entries = lines[lines.index("files:") + 1 :]
    listed = [line.split(None, 1)[1].strip() for line in entries if line.strip()]
    for name in ("NIQL_VERSION", *listed):
        (destination / NIQL / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / NIQL / name, destination / NIQL / name)
    return destination


@pytest.fixture(autouse=True)
def _empty_home(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setitem(globals(), "_HOME", home)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _vendored_copy(ROOT, tmp_path / "repo")


def _env(**overrides: str) -> dict[str, str]:
    """The process's environment for the tests' git and check commands, with ``overrides``.

    It drops every inherited GIT_* variable: a Git hook that runs pytest sets GIT_INDEX_FILE and
    GIT_DIR, which would point the scratch repository's commands at the caller's repository. It
    also gives them an empty home and configuration directory, and no system configuration, so no
    Git setting of the developer's or the host's (an excludes file, attributes, a line-ending
    conversion) changes what they stage. The overrides come last.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        HOME=str(_HOME), XDG_CONFIG_HOME=str(_HOME), GIT_CONFIG_NOSYSTEM="1", GIT_ATTR_NOSYSTEM="1"
    )
    env.update(overrides)
    return env


def _check(
    repo: Path, *options: str, cwd: Path | None = None, **env: str
) -> subprocess.CompletedProcess:
    command = [sys.executable, str(repo / "scripts/check_niql_vendor.py"), "--root", str(repo)]
    return subprocess.run(
        [*command, *options], capture_output=True, text=True, timeout=60, cwd=cwd, env=_env(**env)
    )


def _git(repo: Path, *args: str, **env: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
        timeout=60,
        text=True,
        env=_env(**env),
    ).stdout.strip()


@pytest.fixture
def staged(repo: Path) -> Path:
    """``repo`` as a Git work tree whose index holds every file of the copy, as a commit would."""
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    return repo


def test_the_vendored_copy_matches_its_manifest(repo: Path):
    result = _check(repo)
    assert result.returncode == 0, result.stderr


def test_the_copy_leaves_files_the_manifest_does_not_list_behind(tmp_path: Path):
    """The tests' copy of the vendored directory holds NIQL_VERSION and the files it lists.

    So a local build's object beside them in the tree the tests run from, as the index check's
    test below makes, does not fail every check that expects a clean copy. Fail-before: the copy
    took the directory whole, and the check of a copy returned 1 for the object.
    """
    source = _vendored_copy(ROOT, tmp_path / "source")
    (source / NIQL / "niql_lib.o").write_bytes(b"\x7fELF")
    result = _check(_vendored_copy(source, tmp_path / "copy"))
    assert result.returncode == 0, result.stderr


def test_an_edit_without_a_manifest_update_fails(repo: Path):
    source = repo / NIQL / "src/niql_slice.c"
    source.write_bytes(source.read_bytes() + b"/* edited */\n")
    result = _check(repo)
    assert result.returncode == 1
    assert "niql/src/niql_slice.c: differs from its NIQL_VERSION sha256" in result.stderr


def test_an_unlisted_or_missing_file_fails(repo: Path):
    (repo / NIQL / "src/extra.c").write_text("int extra;\n")
    (repo / NIQL / "README.md").unlink()
    result = _check(repo)
    assert result.returncode == 1
    assert "niql/src/extra.c: not listed in NIQL_VERSION" in result.stderr
    assert "niql/README.md: listed in NIQL_VERSION but missing" in result.stderr


def test_a_manifest_without_its_file_list_fails(repo: Path):
    manifest = repo / NIQL / "NIQL_VERSION"
    manifest.write_text(manifest.read_text().split("files:")[0])
    result = _check(repo)
    assert result.returncode == 1
    assert "no files: section" in result.stderr


def test_a_path_listed_twice_fails(repo: Path):
    """A stale sha256 followed by the right one for the same path must not pass."""
    manifest = repo / NIQL / "NIQL_VERSION"
    lines = manifest.read_text().splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if line.split()[-1:] == ["README.md"])
    lines.insert(at, f"{'0' * 64}  README.md\n")
    manifest.write_text("".join(lines))
    result = _check(repo)
    assert result.returncode == 1
    assert "README.md is listed twice" in result.stderr


def test_the_index_check_ignores_files_the_index_does_not_hold(staged: Path):
    """A local build's objects left in the directory do not fail the hook's check.

    They are not part of the commit; the directory check, for a copy not yet staged, still
    reports them.
    """
    (staged / NIQL / "niql_lib.o").write_bytes(b"\x7fELF")
    result = _check(staged, "--index")
    assert result.returncode == 0, result.stderr
    result = _check(staged)
    assert result.returncode == 1
    assert "niql/niql_lib.o: not listed in NIQL_VERSION" in result.stderr


@pytest.mark.parametrize("excluded", [False, True], ids=["plain", "developer_excludes"])
def test_the_index_check_refuses_a_staged_file_the_manifest_does_not_list(
    staged: Path, excluded: bool, tmp_path: Path, monkeypatch
):
    """The index check refuses a staged file that the manifest does not list.

    ``excluded``: the developer's own Git excludes file names extra.c. The tests' git commands
    read no user or system configuration, so the explicit add still stages the file.
    Fail-before (``excluded``): the add failed, the path being ignored.
    """
    if excluded:
        developer = tmp_path / "developer"
        (developer / "git").mkdir(parents=True)
        (developer / "git" / "ignore").write_text("extra.c\n")
        monkeypatch.setenv("HOME", str(developer))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(developer))
    (staged / NIQL / "src/extra.c").write_text("int extra;\n")
    _git(staged, "add", str(NIQL / "src/extra.c"))
    result = _check(staged, "--index")
    assert result.returncode == 1
    assert "niql/src/extra.c: not listed in NIQL_VERSION" in result.stderr


def test_the_index_check_judges_the_staged_bytes(staged: Path):
    """An edit that is not staged is not part of the commit; once staged, it fails the check.

    It fails it against the staged manifest: the manifest's update for the edit, left unstaged, is
    not part of the commit either, while the directory check, which reads both files as they
    stand, passes. A check that read the work tree's manifest in both modes would pass the commit.
    """
    source = staged / NIQL / "src/niql_slice.c"
    source.write_bytes(source.read_bytes() + b"/* edited */\n")
    result = _check(staged, "--index")
    assert result.returncode == 0, result.stderr
    _git(staged, "add", str(NIQL / "src/niql_slice.c"))
    manifest = staged / NIQL / "NIQL_VERSION"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest.write_text(
        "".join(
            f"{digest}  src/niql_slice.c\n" if line.split()[-1:] == ["src/niql_slice.c"] else line
            for line in manifest.read_text().splitlines(keepends=True)
        )
    )
    result = _check(staged)
    assert result.returncode == 0, result.stderr
    result = _check(staged, "--index")
    assert result.returncode == 1
    assert "niql/src/niql_slice.c: differs from its NIQL_VERSION sha256" in result.stderr


def test_the_index_check_reads_the_index_that_git_commit_a_names(staged: Path):
    """The check reads the index that ``git commit -a`` names, not the default one.

    ``git commit -a`` hands the hook a temporary index through GIT_INDEX_FILE, which it may name
    relative to the hook's directory; the check runs git from the repository's root, so it
    resolves that path first.
    """
    other = staged / ".git" / "commit-a-index"
    shutil.copy(staged / ".git" / "index", other)
    (staged / NIQL / "src/extra.c").write_text("int extra;\n")
    _git(staged, "add", str(NIQL / "src/extra.c"), GIT_INDEX_FILE=str(other))
    result = _check(staged, "--index")
    assert result.returncode == 0, result.stderr
    for index, cwd in ((str(other), None), ("../.git/commit-a-index", staged / "scripts")):
        result = _check(staged, "--index", cwd=cwd, GIT_INDEX_FILE=index)
        assert result.returncode == 1, index
        assert "niql/src/extra.c: not listed in NIQL_VERSION" in result.stderr, result.stderr


def test_the_tests_leave_the_callers_git_index_alone(repo: Path, monkeypatch):
    """The tests' commands leave the index of the repository that runs them alone.

    A Git hook that runs pytest hands it GIT_INDEX_FILE and GIT_DIR, which name the caller's
    repository. The tests' git and check commands drop every inherited GIT_* variable, so the
    scratch repository's ``git add -A`` stages into its own index, and the caller's index keeps
    its bytes.
    """
    with tempfile.TemporaryDirectory() as directory:
        outer = Path(directory)
        (outer / "kept.txt").write_text("the caller's file\n")
        _git(outer, "init", "-q")
        _git(outer, "add", "kept.txt")
        index = (outer / ".git" / "index").read_bytes()
        monkeypatch.setenv("GIT_DIR", str(outer / ".git"))
        monkeypatch.setenv("GIT_INDEX_FILE", str(outer / ".git" / "index"))
        _git(repo, "init", "-q")
        _git(repo, "add", "-A")
        assert (outer / ".git" / "index").read_bytes() == index
        assert (repo / ".git" / "index").is_file()
        result = _check(repo, "--index")
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("dangling", [True, False], ids=["dangling", "live"])
def test_both_checks_read_a_symbolic_link_as_git_records_it(staged: Path, dangling: bool):
    """Both checks read a symbolic link as Git records it: by the path it points to.

    That holds whether or not the path exists, so the two checks agree: a dangling link is a file
    the manifest does not list, and a link to a listed file's bytes is not that file.
    Fail-before: the directory check skipped the dangling link and read through the live one, so
    it passed both, which the index check refused.
    """
    if dangling:
        name, problem = "src/gone.c", "not listed in NIQL_VERSION"
        os.symlink("missing.c", staged / NIQL / name)
    else:
        name, problem = "src/niql_slice.c", "differs from its NIQL_VERSION sha256"
        link, outside = staged / NIQL / name, staged / "niql_slice.c"
        link.rename(outside)
        os.symlink(os.path.relpath(outside, link.parent), link)
    _git(staged, "add", str(NIQL / name))
    for options in ((), ("--index",)):
        result = _check(staged, *options)
        assert result.returncode == 1, options
        assert f"niql/{name}: {problem}" in result.stderr, (options, result.stderr)


def test_the_index_check_reads_the_staged_object_not_its_replacement(staged: Path):
    """The index check judges the staged bytes, not an object that ``git replace`` puts instead.

    The commit holds the staged bytes. Fail-before: a staged edit that a replacement mapped to the
    listed bytes passed.
    """
    path = NIQL / "src/niql_slice.c"
    listed = (staged / path).read_bytes()
    (staged / path).write_bytes(listed + b"/* edited */\n")
    _git(staged, "add", str(path))
    edited = _git(staged, "rev-parse", f":{path.as_posix()}")
    (staged / path).write_bytes(listed)
    _git(staged, "replace", edited, _git(staged, "hash-object", "-w", str(path)))
    result = _check(staged, "--index")
    assert result.returncode == 1
    assert "niql/src/niql_slice.c: differs from its NIQL_VERSION sha256" in result.stderr
