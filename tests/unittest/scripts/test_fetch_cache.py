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
"""End-to-end tests for ``3rdparty/fetch_cache.py update``.

Hermetic — every fixture is a tiny git repo built locally, so the suite
runs in CI with no network and no GitHub access.  Each cycle ends by
cloning with ``git clone --reference <bare>`` and checking that the
consumer holds **zero git objects of its own**: that is what proves the
reference mechanism actually carried the bytes.

Coverage:

* top-level dep, full and shallow modes — initial update, then a fresh
  src at a new commit re-updates the same bare; both consumers end up
  object-less;
* parent dep with a nested submodule — bare materializes for parent and
  submodule, both consumer git dirs are object-less;
* LFS-tracked binary — the oid lands in the bare's LFS pool with bytes
  matching the source.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.cpu_only


REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FETCH_CACHE = REPO_ROOT / "3rdparty" / "fetch_cache.py"
FETCH_CACHE_WRAPPER = REPO_ROOT / "3rdparty" / "fetch_cache_wrapper.py"

# Hermetic git identity so the test doesn't read the host's git config.
_GIT_IDENT = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _env() -> dict[str, str]:
    e = os.environ.copy()
    e.update(_GIT_IDENT)
    return e


def _run(cmd, *, cwd=None, check=True):
    return subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        env=_env(),
        check=check,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _git(*args, cwd=None, check=True):
    """Plain git with `protocol.file.allow=always`.

    Permits fixture clones from `file://` upstreams (top-level and
    submodule) regardless of the host's default `protocol.allow` policy.
    """
    return _run(
        ["git", "-c", "protocol.file.allow=always", *args],
        cwd=cwd,
        check=check,
    )


def _file_url(path: Path) -> str:
    """``file://`` URL for *path*.

    Forces ``git clone`` to use the smart protocol instead of git's
    local-clone optimization (hardlink/copy of objects, no haves
    advertised).  Production cmake clones from `https://github.com/...`
    URLs which always use the smart protocol; the test fixture lives
    on local disk, so this prefix is what makes ``--reference``
    actually carry the load via alternates.
    """
    return f"file://{path.resolve()}"


def _have_lfs() -> bool:
    try:
        return (
            subprocess.run(["git", "lfs", "version"], capture_output=True, timeout=30).returncode
            == 0
        )
    except FileNotFoundError:
        return False


def _fetch_cache_update(cache_dir: Path, src: Path) -> None:
    r = _run(
        [sys.executable, FETCH_CACHE, "update", "--cache-dir", cache_dir, "--src", src],
    )
    assert r.returncode == 0, f"fetch_cache.py failed:\n{r.stdout}\n{r.stderr}"


def _local_object_counts(repo: Path) -> tuple[int, int]:
    """Return ``(loose, in_pack)`` counts excluding alternates.

    A `clone --reference <bare>` that fully covered upstream history
    produces ``(0, 0)`` — the bare carried every object via alternates,
    the consumer holds none of its own.
    """
    r = _git("-C", repo, "count-objects", "-v")
    loose, in_pack = 0, 0
    for line in r.stdout.splitlines():
        key, _, val = line.partition(":")
        if key == "count":
            loose = int(val.strip())
        elif key == "in-pack":
            in_pack = int(val.strip())
    return loose, in_pack


def _alternates_target(gitdir: Path) -> str | None:
    alt = gitdir / "objects" / "info" / "alternates"
    if not alt.is_file():
        return None
    return alt.read_text().strip()


def _init_bare(path: Path) -> Path:
    _git("init", "--bare", "--initial-branch=main", path)
    return path


def _init_worktree(path: Path, origin_url: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git("init", "--initial-branch=main", path)
    _git("remote", "add", "origin", origin_url, cwd=path)
    return path


def _commit(worktree: Path, files: dict[str, bytes], msg: str) -> None:
    for name, content in files.items():
        p = worktree / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    _git("add", "-A", cwd=worktree)
    _git("commit", "-m", msg, cwd=worktree)


def _set_origin_url(worktree: Path, url: str) -> None:
    """Re-point a freshly-cloned worktree's origin at a stable URL.

    The test's upstream lives at a tempdir path, but the cache key
    `_repo_name(remote.origin.url)` should be deterministic across
    runs.
    """
    _git("remote", "set-url", "origin", url, cwd=worktree)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Per-test workspace — pytest auto-cleans tmp_path."""
    (tmp_path / "cache").mkdir()
    return tmp_path


# ---------------------------------------------------------------------------
# top-level dep — two cycles, full and shallow
# ---------------------------------------------------------------------------


def _run_top_level_cycles(workspace: Path, *, shallow: bool) -> None:
    cache = workspace / "cache"
    upstream = _init_bare(workspace / "upstream.git")
    origin_url = "https://example.com/sample.git"
    sub = "shallow" if shallow else "full"
    bare = cache / sub / "sample.git"

    # Seed worktree drives upstream's history (bare repos can't take
    # commits directly).
    seed = _init_worktree(workspace / "seed", str(upstream))
    _commit(seed, {"a.txt": b"first\n"}, "c1")
    _git("push", "origin", "main", cwd=seed)

    depth = ["--depth", "1"] if shallow else []
    upstream_url = _file_url(upstream)

    # Cycle 1: clone seed→src1, update cache, fresh consumer must be
    # object-less.  All clones from upstream use file:// so --depth
    # actually produces a shallow clone (local-path mode ignores
    # --depth) and so --reference clones go through the smart protocol.
    src1 = workspace / "src1"
    _git("clone", *depth, upstream_url, src1)
    _set_origin_url(src1, origin_url)
    _fetch_cache_update(cache, src1)

    assert (bare / "HEAD").is_file(), f"bare not created at {bare}"

    consumer1 = workspace / "consumer1"
    _git("clone", *depth, "--reference", bare, upstream_url, consumer1)
    assert _alternates_target(consumer1 / ".git") == str((bare / "objects").resolve())
    assert _local_object_counts(consumer1) == (0, 0), (
        "cycle 1: consumer carries own objects — reference mechanism didn't"
        " carry the upstream content"
    )

    # Cycle 2: new commit upstream → fresh src2 → re-update same bare →
    # fresh consumer at the new tip must still be object-less.
    _commit(seed, {"a.txt": b"second\n"}, "c2")
    _git("push", "origin", "main", cwd=seed)

    src2 = workspace / "src2"
    _git("clone", *depth, upstream_url, src2)
    _set_origin_url(src2, origin_url)
    _fetch_cache_update(cache, src2)

    consumer2 = workspace / "consumer2"
    _git("clone", *depth, "--reference", bare, upstream_url, consumer2)
    assert _local_object_counts(consumer2) == (0, 0), (
        "cycle 2: incremental update didn't carry the new commit's objects into the bare"
    )
    assert (consumer2 / "a.txt").read_bytes() == b"second\n"


def test_top_level_full(workspace: Path) -> None:
    _run_top_level_cycles(workspace, shallow=False)


def test_top_level_shallow(workspace: Path) -> None:
    _run_top_level_cycles(workspace, shallow=True)


# ---------------------------------------------------------------------------
# submodule — bare materializes for both parent and submodule
# ---------------------------------------------------------------------------


def test_submodule(workspace: Path) -> None:
    cache = workspace / "cache"
    parent_upstream = _init_bare(workspace / "parent.git")
    sub_upstream = _init_bare(workspace / "sub.git")

    # Seed the submodule first so the parent's `submodule add` finds a
    # populated remote.
    sub_seed = _init_worktree(workspace / "sub_seed", str(sub_upstream))
    _commit(sub_seed, {"sub.txt": b"sub-v1\n"}, "s1")
    _git("push", "origin", "main", cwd=sub_seed)

    par_seed = _init_worktree(workspace / "par_seed", str(parent_upstream))
    _commit(par_seed, {"top.txt": b"top-v1\n"}, "p1")
    # `submodule add` with a file:// URL: the URL ends up in
    # `.gitmodules`, and the consumer's submodule init below needs the
    # smart protocol (not git's local-clone optimization) so its
    # --reference alternates actually carry the load.
    _git("submodule", "add", _file_url(sub_upstream), "lib/sub", cwd=par_seed)
    _git("commit", "-m", "add submodule", cwd=par_seed)
    _git("push", "origin", "main", cwd=par_seed)

    # Mimic cmake FetchContent populate: clone parent with submodule init.
    src = workspace / "src"
    _git("clone", "--recurse-submodules", parent_upstream, src)
    _set_origin_url(src, "https://example.com/parent.git")

    _fetch_cache_update(cache, src)

    # fetch_cache.py walks <src>/.git/modules/, so the submodule's bare
    # also lands in the cache.  Cache key for the submodule comes from
    # its own remote.origin.url, which `submodule add` set to the local
    # file path — basename is `sub`.
    parent_bare = cache / "full" / "parent.git"
    sub_bare = cache / "full" / "sub.git"
    assert (parent_bare / "HEAD").is_file(), f"missing {parent_bare}"
    assert (sub_bare / "HEAD").is_file(), f"missing {sub_bare}"

    # Consumer: parent clones with parent_bare reference; submodule init
    # uses sub_bare.  Both git dirs must be object-less.
    consumer = workspace / "consumer"
    _git("clone", "--reference", parent_bare, _file_url(parent_upstream), consumer)
    _git("submodule", "update", "--init", "--reference", sub_bare, cwd=consumer)

    assert _local_object_counts(consumer) == (0, 0), "parent consumer carries own objects"

    # Submodule's gitdir is <consumer>/.git/modules/lib/sub.
    submod_gitdir = consumer / ".git" / "modules" / "lib" / "sub"
    assert (submod_gitdir / "HEAD").is_file()
    assert _alternates_target(submod_gitdir) == str((sub_bare / "objects").resolve())
    assert _local_object_counts(consumer / "lib" / "sub") == (0, 0), (
        "submodule consumer carries own objects"
    )


# ---------------------------------------------------------------------------
# LFS — oid lands in the bare's pool
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _have_lfs(), reason="git-lfs not installed")
def test_lfs_pool(workspace: Path) -> None:
    cache = workspace / "cache"
    src = workspace / "src"
    src.mkdir()

    # No upstream needed: fetch_cache.py reads LFS objects from the
    # src worktree directly.  Cache key comes from remote.origin.url.
    _git("init", "--initial-branch=main", src)
    _git("remote", "add", "origin", "https://example.com/with-lfs.git", cwd=src)
    _git("lfs", "install", "--local", cwd=src)
    _git("lfs", "track", "*.bin", cwd=src)

    payload = b"A" * 4096 + b"\n"
    oid = hashlib.sha256(payload).hexdigest()
    (src / "a.bin").write_bytes(payload)
    _git("add", "-A", cwd=src)
    _git("commit", "-m", "add lfs blob", cwd=src)

    # Clean filter places oid under src/.git/lfs/objects/.
    src_lfs_path = src / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
    assert src_lfs_path.is_file(), f"LFS clean filter didn't write {src_lfs_path}"
    assert src_lfs_path.read_bytes() == payload

    _fetch_cache_update(cache, src)

    bare_lfs_path = cache / "full" / "with-lfs.git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
    assert bare_lfs_path.is_file(), f"fetch_cache.py didn't ingest oid into {bare_lfs_path}"
    assert bare_lfs_path.read_bytes() == payload, "ingested LFS bytes differ from src"

    # Re-run: idempotent (existing oid skipped, no error).
    bare_inode = bare_lfs_path.stat().st_ino
    _fetch_cache_update(cache, src)
    assert bare_lfs_path.is_file()
    assert bare_lfs_path.stat().st_ino == bare_inode, (
        "second update unexpectedly rewrote the existing LFS object"
    )


def _load_wrapper_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_cache_wrapper", FETCH_CACHE_WRAPPER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_wrapper(
    cache_dir: Path, *args: str | Path, cwd: Path | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    env = _env()
    real_git = shutil.which("git")
    assert real_git is not None, "git binary not found on PATH"
    env["_TRTLLM_REAL_GIT"] = real_git
    env["TRTLLM_FETCHCONTENT_CACHE"] = str(cache_dir)
    return subprocess.run(
        [
            sys.executable,
            str(FETCH_CACHE_WRAPPER),
            "-c",
            "protocol.file.allow=always",
            *(str(a) for a in args),
        ],
        cwd=str(cwd) if cwd else None,
        env=env,
        check=check,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _setup_multi_submodule_fixture(workspace: Path) -> tuple[Path, Path, dict[str, Path]]:
    """Build a parent repo with three submodules and populate a cache for all of them."""
    cache = workspace / "cache"
    parent_upstream = _init_bare(workspace / "parent.git")
    sub_specs = {
        "cares": "third_party/cares/cares",
        "re2": "third_party/re2",
        "skipped": "third_party/skipped",
    }
    sub_upstreams: dict[str, Path] = {}
    for name in sub_specs:
        upstream = _init_bare(workspace / f"{name}.git")
        seed = _init_worktree(workspace / f"{name}_seed", str(upstream))
        _commit(seed, {f"{name}.txt": f"{name}-v1\n".encode()}, f"init {name}")
        _git("push", "origin", "main", cwd=seed)
        sub_upstreams[name] = upstream

    par_seed = _init_worktree(workspace / "par_seed", str(parent_upstream))
    _commit(par_seed, {"top.txt": b"top-v1\n"}, "p1")
    for name, rel_path in sub_specs.items():
        _git("submodule", "add", _file_url(sub_upstreams[name]), rel_path, cwd=par_seed)
    _git("commit", "-m", "add three submodules", cwd=par_seed)
    _git("push", "origin", "main", cwd=par_seed)

    src = workspace / "src"
    _git("clone", "--recurse-submodules", parent_upstream, src)
    _set_origin_url(src, "https://example.com/parent.git")
    _fetch_cache_update(cache, src)

    bares = {name: cache / "full" / f"{name}.git" for name in sub_specs}
    for bare in bares.values():
        assert (bare / "HEAD").is_file(), f"missing {bare}"
    return cache, parent_upstream, bares


# ---------------------------------------------------------------------------
# wrapper — submodule update --init with selective positional paths
# ---------------------------------------------------------------------------


def test_wrapper_submodule_parser_and_filter() -> None:
    wrapper = _load_wrapper_module()
    parser = wrapper._make_submodule_update_parser()

    ns_pos = wrapper._strict_parse(
        parser,
        ["--recursive", "--init", "third_party/cares/cares", "third_party/re2", "third_party/zlib"],
        "git submodule update",
    )
    assert ns_pos.init is True
    assert ns_pos.recursive is True
    assert ns_pos.paths == ["third_party/cares/cares", "third_party/re2", "third_party/zlib"]

    ns_sep = wrapper._strict_parse(
        parser,
        ["--init", "--", "third_party/re2/", "./third_party/zlib"],
        "git submodule update",
    )
    assert ns_sep.init is True
    assert ns_sep.recursive is False
    assert ns_sep.paths == ["third_party/re2/", "./third_party/zlib"]

    ns_empty = wrapper._strict_parse(parser, ["--init"], "git submodule update")
    assert ns_empty.paths == []

    with pytest.raises(RuntimeError, match="unrecognized `git submodule update`"):
        wrapper._strict_parse(parser, ["--init", "--unknown-flag"], "git submodule update")

    entries = [
        ('submodule."third_party/cares/cares"', "third_party/cares/cares"),
        ('submodule."third_party/re2"', "third_party/re2"),
        ('submodule."third_party/skipped"', "third_party/skipped"),
    ]
    matched, unmatched = wrapper._filter_submodules(
        entries,
        ["./third_party/cares/cares/", "third_party/re2"],
    )
    assert [path for _, path in matched] == ["third_party/cares/cares", "third_party/re2"]
    assert unmatched == []

    # Directory-prefix match covers nested submodules under third_party/cares.
    matched_prefix, unmatched_prefix = wrapper._filter_submodules(entries, ["third_party/cares"])
    assert [path for _, path in matched_prefix] == ["third_party/cares/cares"]
    assert unmatched_prefix == []

    # Unknown, empty, or absolute paths are reported as unmatched for native git delegation.
    matched_unknown, unmatched_unknown = wrapper._filter_submodules(
        entries,
        ["third_party/re2", "third_party/nonexistent", "/", ""],
    )
    assert [path for _, path in matched_unknown] == ["third_party/re2"]
    assert unmatched_unknown == ["third_party/nonexistent", "/", ""]


@pytest.mark.parametrize(
    ("update_args", "expected_present", "expected_absent"),
    [
        (
            ["--recursive", "--init", "third_party/cares/cares", "third_party/re2"],
            [("cares", "third_party/cares/cares"), ("re2", "third_party/re2")],
            [("skipped", "third_party/skipped")],
        ),
        (
            ["--recursive", "--init", "--", "./third_party/cares/cares/", "third_party/re2/"],
            [("cares", "third_party/cares/cares"), ("re2", "third_party/re2")],
            [("skipped", "third_party/skipped")],
        ),
        (
            ["--recursive", "--init"],
            [
                ("cares", "third_party/cares/cares"),
                ("re2", "third_party/re2"),
                ("skipped", "third_party/skipped"),
            ],
            [],
        ),
    ],
    ids=["positional-paths", "double-dash-normalized-paths", "all-when-no-paths"],
)
def test_wrapper_submodule_update_selective_paths(
    workspace: Path,
    update_args: list[str],
    expected_present: list[tuple[str, str]],
    expected_absent: list[tuple[str, str]],
) -> None:
    cache, parent_upstream, bares = _setup_multi_submodule_fixture(workspace)

    consumer = workspace / "consumer"
    _git("clone", _file_url(parent_upstream), consumer)

    res = _run_wrapper(cache, "submodule", "update", *update_args, cwd=consumer)
    assert res.returncode == 0, f"wrapper failed:\n{res.stdout}\n{res.stderr}"

    # Requested submodules were initialized using the cache reference (zero own objects).
    for name, rel_path in expected_present:
        assert (consumer / rel_path / f"{name}.txt").read_bytes() == f"{name}-v1\n".encode()
        gitdir = consumer / ".git" / "modules" / rel_path
        assert _alternates_target(gitdir) == str((bares[name] / "objects").resolve())
        assert _local_object_counts(consumer / rel_path) == (0, 0)

    # Unrequested submodules must NOT have been cloned or initialized.
    for name, rel_path in expected_absent:
        assert not (consumer / rel_path / f"{name}.txt").exists()
        assert not (consumer / ".git" / "modules" / rel_path).exists()


def test_wrapper_submodule_update_unmatched_path_matches_git_error(workspace: Path) -> None:
    cache, parent_upstream, _ = _setup_multi_submodule_fixture(workspace)

    consumer = workspace / "consumer"
    _git("clone", _file_url(parent_upstream), consumer)

    res = _run_wrapper(
        cache,
        "submodule",
        "update",
        "--init",
        "--",
        "third_party/re2",
        "third_party/does_not_exist",
        cwd=consumer,
        check=False,
    )
    assert res.returncode != 0
    assert "did not match" in res.stderr
    assert not (consumer / "third_party" / "re2" / "re2.txt").exists()


def test_wrapper_recursive_submodule_strips_git_dir_and_work_tree(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapper = _load_wrapper_module()
    raw_global_args = [
        "-C",
        "/tmp/a",
        "-C/tmp/b",
        "--git-dir",
        "/tmp/repo/.git",
        "--work-tree",
        "/tmp/repo",
        "--git-dir=/tmp/repo2/.git",
        "--work-tree=/tmp/repo2",
        "-c",
        "foo=bar",
        "-c",
        "--git-dir",
        "-c",
        "protocol.file.allow=always",
    ]
    assert wrapper._strip_global_opts(raw_global_args, wrapper._REPO_GLOBAL_OPTS) == [
        "-c",
        "foo=bar",
        "-c",
        "--git-dir",
        "-c",
        "protocol.file.allow=always",
    ]
    assert wrapper._strip_global_opts(raw_global_args, wrapper._DIR_GLOBAL_OPTS) == [
        "--git-dir",
        "/tmp/repo/.git",
        "--work-tree",
        "/tmp/repo",
        "--git-dir=/tmp/repo2/.git",
        "--work-tree=/tmp/repo2",
        "-c",
        "foo=bar",
        "-c",
        "--git-dir",
        "-c",
        "protocol.file.allow=always",
    ]

    # Unit check on handle_submodule() recursive dispatch: parent commands keep
    # --git-dir/--work-tree, while the recursive invocation strips them,
    # preserves -c foo=bar, runs in the child submodule cwd, and terminates.
    top = workspace / "fake_parent"
    sub_dir = top / "mid"
    sub_dir.mkdir(parents=True)
    (top / ".gitmodules").write_text('[submodule "mid"]\n\tpath = mid\n\turl = file:///mid.git\n')
    (sub_dir / ".gitmodules").write_text(
        '[submodule "leaf"]\n\tpath = leaf\n\turl = file:///leaf.git\n'
    )

    recorded_cmds: list[tuple[list[str], str | None]] = []

    def fake_run(
        cmd: list[str],
        *,
        cwd: str | None = None,
        capture_output: bool = False,
        text: bool = False,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append((list(cmd), cwd))
        if "rev-parse" in cmd and "--show-toplevel" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{top}\n", stderr="")
        if "config" in cmd and "--get-regexp" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="submodule.mid.path mid\n", stderr="")
        if "config" in cmd and "--get" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="file:///mid.git\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    git_dir = str((top / ".git").resolve())
    work_tree = str(top.resolve())
    with monkeypatch.context() as mp:
        mp.setattr(wrapper, "REAL_GIT", "/usr/bin/git")
        mp.setattr(wrapper, "CACHE_DIR", str(workspace / "cache"))
        mp.setattr(wrapper.subprocess, "run", fake_run)
        with pytest.raises(SystemExit) as exc_info:
            wrapper.handle_submodule(
                ["--git-dir", git_dir, "--work-tree", work_tree, "-c", "foo=bar"],
                ["update", "--init", "--recursive"],
            )
    assert exc_info.value.code == 0

    parent_update_cmds = [
        (cmd, cwd) for cmd, cwd in recorded_cmds if cmd[0] == "/usr/bin/git" and "submodule" in cmd
    ]
    assert len(parent_update_cmds) == 1
    parent_cmd, parent_cwd = parent_update_cmds[0]
    assert parent_cwd == str(top)
    assert "--git-dir" in parent_cmd
    assert git_dir in parent_cmd
    assert "--work-tree" in parent_cmd
    assert work_tree in parent_cmd
    assert ["-c", "foo=bar"] == parent_cmd[parent_cmd.index("-c") : parent_cmd.index("-c") + 2]

    recursive_cmds = [
        (cmd, cwd)
        for cmd, cwd in recorded_cmds
        if cmd[0] == sys.executable and cmd[1] == str(FETCH_CACHE_WRAPPER)
    ]
    assert len(recursive_cmds) == 1
    rec_cmd, rec_cwd = recursive_cmds[0]
    assert rec_cwd == str(sub_dir)
    assert rec_cmd == [
        sys.executable,
        str(FETCH_CACHE_WRAPPER),
        "-c",
        "foo=bar",
        "submodule",
        "update",
        "--init",
        "--recursive",
    ]

    # End-to-end check with real nested submodules (parent -> mid -> leaf)
    # invoked with explicit absolute --git-dir and --work-tree from an
    # unrelated working directory.
    cache = workspace / "e2e_cache"
    cache.mkdir()
    leaf_upstream = _init_bare(workspace / "leaf.git")
    leaf_seed = _init_worktree(workspace / "leaf_seed", str(leaf_upstream))
    _commit(leaf_seed, {"leaf.txt": b"leaf-v1\n"}, "l1")
    _git("push", "origin", "main", cwd=leaf_seed)

    mid_upstream = _init_bare(workspace / "mid.git")
    mid_seed = _init_worktree(workspace / "mid_seed", str(mid_upstream))
    _commit(mid_seed, {"mid.txt": b"mid-v1\n"}, "m1")
    _git("submodule", "add", _file_url(leaf_upstream), "nested/leaf", cwd=mid_seed)
    _git("commit", "-m", "add leaf submodule", cwd=mid_seed)
    _git("push", "origin", "main", cwd=mid_seed)

    parent_upstream = _init_bare(workspace / "nested_parent.git")
    par_seed = _init_worktree(workspace / "nested_par_seed", str(parent_upstream))
    _commit(par_seed, {"top.txt": b"top-v1\n"}, "p1")
    _git("submodule", "add", _file_url(mid_upstream), "deps/mid", cwd=par_seed)
    _git("commit", "-m", "add mid submodule", cwd=par_seed)
    _git("push", "origin", "main", cwd=par_seed)

    src = workspace / "nested_src"
    _git("clone", "--recurse-submodules", parent_upstream, src)
    _set_origin_url(src, "https://example.com/nested_parent.git")
    _fetch_cache_update(cache, src)

    consumer = workspace / "nested_consumer"
    _git("clone", _file_url(parent_upstream), consumer)
    outside_cwd = workspace / "outside"
    outside_cwd.mkdir()

    res = _run_wrapper(
        cache,
        "--git-dir",
        (consumer / ".git").resolve(),
        "--work-tree",
        consumer.resolve(),
        "-c",
        "foo.bar=baz",
        "submodule",
        "update",
        "--init",
        "--recursive",
        cwd=outside_cwd,
    )
    assert res.returncode == 0, f"nested recursive wrapper failed:\n{res.stdout}\n{res.stderr}"
    assert (consumer / "deps" / "mid" / "mid.txt").read_bytes() == b"mid-v1\n"
    assert (consumer / "deps" / "mid" / "nested" / "leaf" / "leaf.txt").read_bytes() == b"leaf-v1\n"
    assert _local_object_counts(consumer / "deps" / "mid") == (0, 0)
    assert _local_object_counts(consumer / "deps" / "mid" / "nested" / "leaf") == (0, 0)

    # Relative --git-dir / --work-tree variant from an outside directory.
    rel_consumer = workspace / "nested_consumer_rel"
    _git("clone", _file_url(parent_upstream), rel_consumer)
    res_rel = _run_wrapper(
        cache,
        f"--git-dir=../{rel_consumer.name}/.git",
        "--work-tree",
        f"../{rel_consumer.name}",
        "submodule",
        "update",
        "--init",
        "--recursive",
        cwd=outside_cwd,
    )
    assert res_rel.returncode == 0, (
        f"relative --git-dir/--work-tree wrapper failed:\n{res_rel.stdout}\n{res_rel.stderr}"
    )
    assert (
        rel_consumer / "deps" / "mid" / "nested" / "leaf" / "leaf.txt"
    ).read_bytes() == b"leaf-v1\n"


def test_submodule_update_failure_and_retry_propagation(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate direct, fallback-retry, and recursive submodule update exit codes."""
    wrapper = _load_wrapper_module()
    top = workspace / "fail_parent"
    sub_a = top / "a"
    sub_b = top / "b"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)
    (top / ".gitmodules").write_text(
        '[submodule "a"]\n\tpath = a\n\turl = file:///a.git\n'
        '[submodule "b"]\n\tpath = b\n\turl = file:///b.git\n'
    )
    (sub_a / ".gitmodules").write_text('[submodule "leaf"]\n\tpath = leaf\n\turl = file:///l.git\n')

    def _run_case(
        *,
        ref_map: dict[str, str | None],
        outcomes: list[int],
        recursive: bool = False,
    ) -> tuple[int, list[list[str]]]:
        seen: list[list[str]] = []
        idx = 0

        def fake_run(
            cmd: list[str],
            *,
            cwd: str | None = None,
            capture_output: bool = False,
            text: bool = False,
            check: bool = False,
        ) -> subprocess.CompletedProcess[str]:
            nonlocal idx
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{top}\n", stderr="")
            if "config" in cmd and "--get-regexp" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="submodule.a.path a\nsubmodule.b.path b\n", stderr=""
                )
            if "config" in cmd and "--get" in cmd:
                sec = cmd[-1].rsplit(".", 1)[0]
                name = sec.split(".")[-1]
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"file:///{name}.git\n", stderr=""
                )
            seen.append(list(cmd))
            rc = outcomes[idx]
            idx += 1
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        sub_args = ["update", "--init", "--recursive"] if recursive else ["update", "--init"]
        with monkeypatch.context() as mp:
            mp.setattr(wrapper, "REAL_GIT", "/usr/bin/git")
            mp.setattr(wrapper, "CACHE_DIR", str(workspace / "cache"))
            mp.setattr(wrapper, "lookup_cache", lambda url, shallow=False: ref_map.get(url))
            mp.setattr(wrapper.subprocess, "run", fake_run)
            with pytest.raises(SystemExit) as exc_info:
                wrapper.handle_submodule([], sub_args)
        assert isinstance(exc_info.value.code, int)
        return exc_info.value.code, seen

    # 1. Direct update failure stops immediately without processing submodule b.
    rc, cmds = _run_case(ref_map={}, outcomes=[17])
    assert rc == 17
    assert len(cmds) == 1 and cmds[0][-1] == "a"

    # 2. --reference failure retries without --reference and succeeds, then continues to b.
    rc, cmds = _run_case(ref_map={"file:///a.git": "/cache/a.git"}, outcomes=[1, 0, 0])
    assert rc == 0
    assert "--reference" in cmds[0] and "--reference" not in cmds[1] and cmds[2][-1] == "b"

    # 3. Failed fallback retry propagates its exit code and halts before b.
    rc, cmds = _run_case(ref_map={"file:///a.git": "/cache/a.git"}, outcomes=[1, 23])
    assert rc == 23
    assert len(cmds) == 2

    # 4. Recursive child failure propagates its exit code.
    rc, cmds = _run_case(ref_map={}, outcomes=[0, 0, 19], recursive=True)
    assert rc == 19
    assert cmds[-1][0] == sys.executable


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
