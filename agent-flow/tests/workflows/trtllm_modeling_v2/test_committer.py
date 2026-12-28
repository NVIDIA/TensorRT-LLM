# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The commit rules, audited against a real git repo.

These tests shell out to real ``git`` on purpose: the audit reads what git
wrote, and a mock of git would test the mock.
"""

from __future__ import annotations

import hashlib
import subprocess

import pytest

from agent_flow.workflows.trtllm_modeling_v2.infra.git import CommitPolicy, audit_commits


def _git(repo, *args, check=True):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=check
    )


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "--object-format=sha1")
    _git(path, "config", "user.email", "t@example.invalid")
    _git(path, "config", "user.name", "Test")
    _git(path, "config", "commit.gpgsign", "false")
    (path / "seed.txt").write_text("seed\n")
    _git(path, "add", "seed.txt")
    _git(path, "commit", "-q", "-m", "seed")
    return path


def _commit_raw(repo, message, path, content="x\n"):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(content)
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def test_audit_commits_finds_every_kind_of_violation(repo):
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    good = _commit_raw(repo, "good\n\nSigned-off-by: Test <t@example.invalid>", "good.py")
    unsigned = _commit_raw(repo, "unsigned", "unsigned.py")
    mismatched = _commit_raw(
        repo, "mismatch\n\nSigned-off-by: Operator <op@example.invalid>", "mismatch.py"
    )
    coauthored = _commit_raw(
        repo,
        "co\n\nCo-authored-by: Bot <b@example.invalid>\nSigned-off-by: Test <t@example.invalid>",
        "co.py",
    )
    (repo / "link").symlink_to("good.py")
    _git(repo, "add", "link")
    _git(repo, "commit", "-q", "-s", "-m", "link")
    link = _git(repo, "rev-parse", "HEAD").stdout.strip()
    placeholder = _commit_raw(
        repo, "ph\n\nSigned-off-by: Test <t@example.invalid>", "pkg/.mcp.json", content=""
    )

    findings = audit_commits(repo, f"{base}..HEAD")
    by_sha: dict[str, list[str]] = {}
    for finding in findings:
        by_sha.setdefault(finding.sha, []).append(finding.problem)
    assert good not in by_sha
    assert by_sha[unsigned] == ["no Signed-off-by"]
    assert "no sign-off carries the author email" in by_sha[mismatched][0]
    assert by_sha[coauthored] == ["carries Co-authored-by"]
    assert by_sha[link] == ["adds a symlink: link"]
    assert by_sha[placeholder] == ["adds a sandbox placeholder: pkg/.mcp.json"]
    assert audit_commits(repo, f"{base}..HEAD", CommitPolicy(allow_co_authors=True)) != findings
    scoped = audit_commits(repo, f"{base}..HEAD", paths=("pkg/",))
    assert {f.sha for f in scoped} == {placeholder}


def _set_first_entry_owner(repo, uid):
    """Record another owner for the index's first entry, as a container's uid mapping shows it."""
    index = repo / ".git" / "index"
    data = bytearray(index.read_bytes()[:-20])
    # After the 12-byte header: ctime, mtime (8 bytes each), dev, ino, mode, then uid.
    data[40:44] = uid.to_bytes(4, "big")
    index.write_bytes(bytes(data) + hashlib.sha1(bytes(data)).digest())


def test_a_file_whose_owner_alone_changed_is_not_a_change(repo):
    """The flow's git queries take a file whose owner alone changed for unchanged.

    Under the default stat comparison git takes a new owner for a possible edit and reads the
    file again; on a large checkout on network storage a status then takes minutes and a 15 s
    query answers nothing. The flow's queries compare size and modification time only.
    """
    from agent_flow.workflows.trtllm_modeling_v2.infra.git import git_output

    _git(repo, "update-index", "--refresh")
    _set_first_entry_owner(repo, (repo / "seed.txt").stat().st_uid ^ 1)
    assert _git(repo, "diff-files", "--name-only").stdout.split() == ["seed.txt"]
    assert git_output(repo, "diff-files", "--name-only") == ""
    assert git_output(repo, "status", "--porcelain", "--untracked-files=all") == ""
    (repo / "seed.txt").write_text("edited\n")
    assert git_output(repo, "status", "--porcelain", "--untracked-files=all") == " M seed.txt\n"


def test_link_native_includes_nested_generated_bindings(repo, tmp_path):
    """Build-generated protobuf packages under tracked subpackages reach snapshots and worktrees."""
    from agent_flow.workflows.trtllm_modeling_v2.infra.git import link_native, native_artifacts

    (repo / ".gitignore").write_text(
        "tensorrt_llm/libs/\n"
        "tensorrt_llm/bindings.*.so\n"
        "tensorrt_llm/contracts/engine/v1/_generated\n"
        "__pycache__/\n"
        "*.egg-info/\n"
    )
    _commit_raw(
        repo,
        "pkg\n\nSigned-off-by: Test <t@example.invalid>",
        "tensorrt_llm/contracts/engine/v1/bindings.py",
    )
    (repo / "tensorrt_llm" / "libs").mkdir(parents=True)
    (repo / "tensorrt_llm" / "bindings.cpython-312.so").write_bytes(b"so")
    gen = repo / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    gen.mkdir(parents=True)
    (gen / "disagg_pb2.py").write_text("X = 1\n")
    (repo / "tensorrt_llm" / "contracts" / "__pycache__").mkdir()

    assert set(native_artifacts(repo)) == {
        "tensorrt_llm/libs",
        "tensorrt_llm/bindings.cpython-312.so",
        "tensorrt_llm/contracts/engine/v1/_generated",
    }

    tree = tmp_path / "tree"
    (tree / "tensorrt_llm" / "contracts" / "engine" / "v1").mkdir(parents=True)
    link_native(repo, tree)
    assert (
        tree / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated" / "disagg_pb2.py"
    ).is_file()


def test_commit_policy_allows_exact_extensionless_files_without_prefix_leak(repo):
    """Allowlisting an extensionless file accepts only that path, not siblings or subtrees."""
    policy = CommitPolicy.from_task(
        {
            "commit_policy": {
                "allowed_paths": [
                    ".github/CODEOWNERS",
                    "docs/source/models/supported-models.md",
                ]
            }
        }
    )
    assert policy.allowed_paths == (
        ".github/CODEOWNERS",
        "docs/source/models/supported-models.md",
    )
    assert policy.path_problem(".github/CODEOWNERS") == ""
    assert policy.path_problem("docs/source/models/supported-models.md") == ""
    for rejected in (
        ".github/workflows/ci.yml",
        ".github/CODEOWNERS2",
        ".github/CODEOWNERS.bak",
        "docs/source/models/supported-models.md.bak",
        "docs/source/models/other.md",
    ):
        assert policy.path_problem(rejected) != "", rejected

    dir_policy = CommitPolicy.from_task(
        {"commit_policy": {"allowed_paths": ["tensorrt_llm", "tests/"]}}
    )
    assert dir_policy.path_problem("tensorrt_llm/foo.py") == ""
    assert dir_policy.path_problem("tests/bar.py") == ""
    assert dir_policy.path_problem("tensorrt_llm2/foo.py") != ""
    assert dir_policy.path_problem("tests2/bar.py") != ""

    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _commit_raw(repo, "own\n\nSigned-off-by: Test <t@example.invalid>", ".github/CODEOWNERS")
    _commit_raw(
        repo,
        "docs\n\nSigned-off-by: Test <t@example.invalid>",
        "docs/source/models/supported-models.md",
    )
    assert audit_commits(repo, f"{base}..HEAD", policy, own=True) == []
    bad = _commit_raw(
        repo, "ci\n\nSigned-off-by: Test <t@example.invalid>", ".github/workflows/ci.yml"
    )
    findings = audit_commits(repo, f"{base}..HEAD", policy, own=True)
    assert [f.sha for f in findings] == [bad]
