# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Promotion lifecycle tests: real local Git, fake GitHub, no network or GPUs."""

from __future__ import annotations

import argparse
import base64
import contextlib
import copy
import dataclasses
import importlib
import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qsl, unquote

import pytest

# tests/unittest/scripts shadows the repository's scripts namespace. Load the
# standalone tool as an isolated package, without editing sys.path.
_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts" / "vendor"
_SPEC = importlib.util.spec_from_file_location(
    "prims_ts_maintenance_test",
    _SCRIPTS / "promote.py",
    submodule_search_locations=[str(_SCRIPTS)],
)
m = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = m
_SPEC.loader.exec_module(m)
sys.modules[f"{_SPEC.name}.promote"] = m
b = importlib.import_module(f"{_SPEC.name}.bot")

_VENDOR = "example-vendor"
_CONSUMER = "NVIDIA/TensorRT-LLM"
_UPSTREAM = "flashinfer-ai/flashinfer"
# A non-ASCII scope: Git quotes such paths unless its output is NUL-separated.
_SCOPED_LOCK = "models/démo/3rdparty/vendor_sources.lock.yaml"

pytestmark = pytest.mark.cpu_only


def _git(
    repo: Path, *args: str, text: str | None = None, allowed_returncodes: tuple[int, ...] = (0,)
) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], input=text, text=True, capture_output=True, timeout=30
    )
    assert result.returncode in allowed_returncodes, result.stderr
    return result.stdout.strip()


def _init(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.name", "Promotion Test")
    _git(path, "config", "user.email", "promotion@example.invalid")
    _git(path, "config", "core.hooksPath", str(path / "empty-hooks"))
    return path


def _write(repo: Path, name: str, content: str) -> None:
    file = repo / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class World(m.GitHub):
    """GitHub facade whose immutable data comes from temporary Git repositories."""

    def __init__(self, root: Path, lock: str = m._LOCK) -> None:
        super().__init__(_CONSUMER, _VENDOR, _UPSTREAM, lock=lock)
        self.root = root
        scope = Path(lock).parent.parent
        self.source = _init(root / "flashinfer")
        _write(self.source, "prims_ts/kernel.py", "VALUE = 0\n")
        self.upstream = _commit(self.source, "upstream baseline")
        _write(self.source, "prims_ts/kernel.py", "VALUE = 1\n")
        self.previous = _commit(self.source, "previous downstream fix")
        _write(self.source, "prims_ts/kernel.py", "VALUE = 2\n")
        self.first = _commit(self.source, "first fix")
        _write(self.source, "prims_ts/kernel.py", "VALUE = 3\n")
        self.reviewed = _commit(self.source, "second fix")
        self.consumer = _init(root / "trtllm")
        assert (
            m.vendor.main(
                [
                    "--lock",
                    str(self.consumer / lock),
                    "create",
                    _VENDOR,
                    "--url",
                    "https://github.com/maintainer/flashinfer.git",
                    "--branch",
                    "trtllm-prims-ts-dev",
                    "--commit",
                    self.previous,
                    "--source",
                    "prims_ts",
                    "--destination",
                    "vendored/prims_ts",
                    "--include",
                    "**/*.py",
                    "--repo",
                    str(self.source),
                ]
            )
            == 0
        )
        self.base = _commit(self.consumer, "previous vendor pin")
        _write(self.consumer, str(scope / "vendored/prims_ts/kernel.py"), "VALUE = 3\n")
        assert (
            m.vendor.main(
                [
                    "--lock",
                    str(self.consumer / lock),
                    "pin",
                    _VENDOR,
                    "--url",
                    "https://github.com/dev/flashinfer.git",
                    "--branch",
                    "tmp-fix",
                    "--commit",
                    self.reviewed,
                    "--repo",
                    str(self.source),
                ]
            )
            == 0
        )
        self.merged = _commit(self.consumer, "merged source update")
        self.main = self.merged
        self.canonical = root / "canonical.git"
        self.fork = root / "trtllm-fork.git"
        _git(root, "clone", "-q", "--bare", str(self.source), str(self.canonical))
        _git(root, "clone", "-q", "--bare", str(self.consumer), str(self.fork))
        _git(self.canonical, "update-ref", "refs/heads/trtllm-prims-ts-dev", self.previous)
        # By default the source forks share objects; tests can isolate their histories.
        self.compare_repositories = {
            _CONSUMER: self.consumer,
            "maintainer/flashinfer": self.source,
            "dev/flashinfer": self.source,
            _UPSTREAM: self.source,
        }
        _git(
            self.consumer, "remote", "add", "fork", "https://github.com/maintainer/TensorRT-LLM.git"
        )
        self.prs: dict[int, dict] = {}
        self.calls: list[tuple[str, str, dict | None]] = []
        self.overrides: dict[str, dict | list] = {}
        self.state = "BLOCKED"
        self.tamper_auto = False
        self.in_queue = False
        self.queue_removals: list[dict] = []
        self.fail_create = False
        self.comments: list[dict] = []
        self.fail_comment_before = False
        self.fail_comment_after = False
        self.git_calls: list[tuple[str, ...]] = []
        self.source_comments: list[dict] = []
        self.source_body = b.metadata.template(_VENDOR, _UPSTREAM).replace(
            "/pull/123", "/pull/4829"
        )

    def add_closed_release_pr(self, number: int) -> None:
        """Model a closed, unmerged release PR that shares the promotion branch."""
        self.prs[number] = {
            "number": number,
            "node_id": f"PR_{number}",
            "head": copy.deepcopy(self.prs[99]["head"]),
            "base": {"ref": f"release/{number}"},
            "state": "closed",
            "merged_at": None,
        }

    def writes_since(self, index: int = 0) -> list[tuple[str, str, dict | None]]:
        return [
            (method, endpoint, payload)
            for method, endpoint, payload in self.calls[index:]
            if method != "GET"
            and not (endpoint == "graphql" and payload and payload["query"].startswith("query("))
        ]

    def args(self, **overrides: object) -> argparse.Namespace:
        values = dict(
            source_pr="17",
            canonical_repo="maintainer/flashinfer",
            canonical_branch="trtllm-prims-ts-dev",
            upstream_pr=["4829"],
            unpaired_reason=None,
            map_upstream=[],
            repo=self.consumer,
            fork=None,
            source_repo=self.source,
            worktree=self.root / "followup",
            publish=False,
            auto_merge=False,
            wait=False,
            timeout=30,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def commit_data(self, repo: Path, sha: str) -> dict:
        return {
            "sha": sha,
            "parents": [{"sha": s} for s in _git(repo, "show", "-s", "--format=%P", sha).split()],
            "commit": {"message": _git(repo, "show", "-s", "--format=%B", sha)},
            "files": [
                {"filename": f}
                for f in _git(
                    repo, "diff-tree", "--no-commit-id", "--name-only", "-z", "-r", sha
                ).split("\0")
                if f
            ],
        }

    def compare(self, repo: str, base: str, head: str, *, all_commits: bool = False) -> dict:
        source = self.compare_repositories[repo]
        for sha in (base, head):
            if not _git(
                source, "rev-parse", "--verify", f"{sha}^{{commit}}", allowed_returncodes=(0, 128)
            ):
                raise RuntimeError(f"HTTP 404: commit {sha} is unavailable in {repo}")
        commits = _git(source, "rev-list", "--reverse", f"{base}..{head}").splitlines()
        return {
            "merge_base_commit": {"sha": _git(source, "merge-base", base, head)},
            "commits": [self.commit_data(source, sha) for sha in commits],
            "total_commits": len(commits),
        }

    def routed_git(
        self,
        repo: Path,
        *args: str,
        text: str | None = None,
        allowed_returncodes: tuple[int, ...] = (0,),
    ) -> str:
        self.git_calls.append(args)
        replacements = {
            "https://github.com/NVIDIA/TensorRT-LLM.git": str(self.consumer),
            "https://github.com/maintainer/TensorRT-LLM.git": str(self.fork),
            "https://github.com/maintainer/flashinfer.git": str(self.canonical),
            "https://github.com/dev/flashinfer.git": str(self.source),
            "https://github.com/flashinfer-ai/flashinfer.git": str(self.source),
        }
        if args[:3] == ("remote", "get-url", "fork"):
            return "https://github.com/maintainer/TensorRT-LLM.git"
        return _git(
            repo,
            *[replacements.get(arg, arg) for arg in args],
            text=text,
            allowed_returncodes=allowed_returncodes,
        )

    def api(
        self, endpoint: str, *, method: str = "GET", payload: dict | None = None
    ) -> dict | list:
        self.calls.append((method, endpoint, payload))
        if method == "GET" and endpoint in self.overrides:
            return copy.deepcopy(self.overrides[endpoint])
        if endpoint == "user":
            return {"login": "maintainer"}
        if endpoint == "graphql":
            query = payload["query"]
            pr = self.prs[99]
            if query.startswith("query"):
                if "timelineItems" in query:
                    return {
                        "data": {
                            "node": {
                                "headRefOid": pr["head"]["sha"],
                                "mergeCommit": {"oid": pr["merge_commit_sha"]},
                                "timelineItems": {"nodes": self.queue_removals},
                            }
                        }
                    }
                assert "baseRefName" in query
                return {
                    "data": {
                        "node": {
                            "headRefOid": pr["head"]["sha"],
                            "baseRefName": pr["base"]["ref"],
                            "mergeStateStatus": self.state,
                            "isMergeQueueEnabled": any(
                                rule["type"] == "merge_queue"
                                for rule in self.overrides.get(
                                    f"repos/{_CONSUMER}/rules/branches/main", []
                                )
                            ),
                            "isInMergeQueue": self.in_queue,
                            "autoMergeRequest": pr["auto_merge"],
                            "merged": pr["merged"],
                            "closed": pr["state"] == "closed",
                        }
                    }
                }
            if "dequeuePullRequest" in query:
                assert payload["variables"]["id"] == pr["node_id"] and self.in_queue
                self.in_queue = False
                return {"data": {}}
            if "disablePullRequestAutoMerge" in query:
                pr["auto_merge"] = None
                return {"data": {}}
            data = payload["variables"]["input"]
            assert data["expectedHeadOid"] == pr["head"]["sha"]
            if "enablePullRequestAutoMerge" in query and "mergeMethod" not in data:
                assert set(data) == {"expectedHeadOid", "pullRequestId"}
                if self.state == "CLEAN":
                    self.in_queue = True
                else:
                    pr["auto_merge"] = {"enabled_by": {"login": "maintainer"}}
            elif "enablePullRequestAutoMerge" in query:
                pr["auto_merge"] = {
                    "merge_method": "squash",
                    "commit_title": data["commitHeadline"],
                    "commit_message": "lost metadata" if self.tamper_auto else data["commitBody"],
                }
            else:
                message = f"{data['commitHeadline']}\n\n{data['commitBody']}\n"
                tree = _git(self.consumer, "rev-parse", f"{pr['head']['sha']}^{{tree}}")
                sha = _git(self.consumer, "commit-tree", tree, "-p", self.main, text=message)
                self.main = sha
                pr.update(merged=True, merged_at="today", state="closed", merge_commit_sha=sha)
            return {"data": {}}
        prefix = "repos/"
        assert endpoint.startswith(prefix), endpoint
        owner, name, *rest = endpoint[len(prefix) :].split("/")
        repository = f"{owner}/{name}"
        route = "/".join(rest)
        if route.startswith("issues/17/comments"):
            if method == "GET":
                return copy.deepcopy(self.source_comments)
            comment = {
                "id": len(self.source_comments) + 1,
                "body": payload["body"],
                "user": {"login": "maintainer"},
            }
            self.source_comments.append(comment)
            return copy.deepcopy(comment)
        if route.startswith("issues/99/comments"):
            if method == "GET":
                page = int(route.rsplit("page=", 1)[1])
                return copy.deepcopy(self.comments[(page - 1) * 100 : page * 100])
            if self.fail_comment_before:
                raise RuntimeError("simulated comment failure before posting")
            comment = {
                "body": payload["body"],
                "user": {"login": "maintainer"},
                "html_url": f"https://github.com/NVIDIA/TensorRT-LLM/pull/99#issuecomment-{len(self.comments) + 1}",
            }
            self.comments.append(comment)
            if self.fail_comment_after:
                raise RuntimeError("simulated comment failure after posting")
            return copy.deepcopy(comment)
        if not route:
            root = _UPSTREAM if name == "flashinfer" else _CONSUMER
            return {
                "source": {"full_name": root},
                "allow_auto_merge": True,
                "allow_squash_merge": True,
            }
        if route == "rules/branches/main":
            return [{"type": "required_status_checks"}]
        if route.startswith("git/ref/heads/"):
            branch = route[len("git/ref/heads/") :]
            if repository == _CONSUMER:
                return {"object": {"sha": self.main}}
            if repository == _UPSTREAM:
                return {"object": {"sha": self.upstream}}
            remote = self.canonical if name == "flashinfer" else self.fork
            result = subprocess.run(
                ["git", "-C", str(remote), "rev-parse", "--verify", f"refs/heads/{branch}"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode:
                raise RuntimeError("HTTP 404")
            return {"object": {"sha": result.stdout.strip()}}
        if route.startswith("contents/"):
            path, sha = route[len("contents/") :].split("?ref=")
            content = _git(self.consumer, "show", f"{sha}:{unquote(path)}") + "\n"
            return {"encoding": "base64", "content": base64.b64encode(content.encode()).decode()}
        if route.startswith("commits/"):
            return self.commit_data(self.consumer, route.split("/")[1])
        if route.startswith("pulls?"):
            if "head=" not in route:
                if "state=open" in route:
                    return copy.deepcopy([pr for pr in self.prs.values() if pr["state"] == "open"])
                return [
                    self.get(f"repos/{_CONSUMER}/pulls/17"),
                    *copy.deepcopy(list(self.prs.values())),
                ]
            filters = dict(parse_qsl(route.split("?", 1)[1]))
            matches = [
                copy.deepcopy(pr)
                for pr in self.prs.values()
                if pr["head"]["label"] == filters["head"]
                and ("base" not in filters or filters["base"] == pr["base"]["ref"])
                and filters.get("state", "open") in ("all", pr["state"])
            ]
            size = int(filters.get("per_page", "30"))
            start = (int(filters.get("page", "1")) - 1) * size
            return matches[start : start + size]
        if route.startswith("pulls/") and "/files?" in route:
            return [{"filename": self.lock}]
        if route == "pulls" and method == "POST":
            if self.fail_create:
                raise RuntimeError("simulated PR creation failure")
            owner, branch = payload["head"].split(":", 1)
            head = _git(self.fork, "rev-parse", f"refs/heads/{branch}")
            self.prs[99] = dict(
                number=99,
                node_id="PR_test",
                state="open",
                merged=False,
                user={"login": "maintainer"},
                head={
                    "sha": head,
                    "ref": branch,
                    "label": payload["head"],
                    "repo": {"full_name": f"{owner}/{payload['head_repo']}"},
                },
                base={"ref": payload["base"]},
                updated_at="2020-01-01T00:00:00Z",
                html_url="https://github.com/NVIDIA/TensorRT-LLM/pull/99",
                body=payload["body"],
                auto_merge=None,
            )
            return copy.deepcopy(self.prs[99])
        if route.startswith("pulls/"):
            number = int(route.split("/")[1])
            if repository == _UPSTREAM:
                return {
                    "number": number,
                    "base": {"ref": "main", "sha": self.upstream},
                    "head": {"sha": self.reviewed},
                    "state": "open",
                    "merged": False,
                    "draft": True,
                }
            if number == 17:
                return {
                    "number": 17,
                    "merged": True,
                    "state": "closed",
                    "merged_at": "2020-01-01T00:00:00Z",
                    "updated_at": "2020-01-01T00:00:00Z",
                    "user": {"login": "author"},
                    "body": self.source_body,
                    "base": {"ref": "main"},
                    "merge_commit_sha": self.merged,
                    "head": {"sha": "a" * 40},
                }
            return copy.deepcopy(self.prs[number])
        raise AssertionError((method, endpoint, payload))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> World:
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    instance = World(tmp_path, getattr(request, "param", m._LOCK))

    def github(*args, lock: str) -> World:
        assert lock == instance.lock
        return instance

    monkeypatch.setattr(m, "_git", instance.routed_git)
    monkeypatch.setattr(m, "GitHub", github)
    return instance


@pytest.mark.parametrize("world", [_SCOPED_LOCK], ids=["scoped-vendor-lock"], indirect=True)
def test_dry_run_has_no_writes_and_pins_merged_not_live_head(
    world: World, capfd: pytest.CaptureFixture
) -> None:
    assert (
        m.main(
            [
                "promote",
                "--vendor",
                _VENDOR,
                "--upstream-repo",
                _UPSTREAM,
                "--canonical-branch",
                "trtllm-prims-ts-dev",
                "--source-pr",
                "17",
                "--canonical-repo",
                "maintainer/flashinfer",
                "--upstream-pr",
                "4829",
                "--repo",
                str(world.consumer),
                "--lock",
                world.lock,
            ]
        )
        == 0
    )
    assert "DRY RUN" in capfd.readouterr().out
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not any(args[0] in ("push", "commit", "worktree") for args in world.git_calls)
    plan = m._make_plan(world.args(), world)
    assert plan.reviewed.commit == world.reviewed
    assert plan.record["changes"][0]["commits"] == [world.first, world.reviewed]
    assert plan.record["upstream_base"] == world.upstream


@pytest.mark.parametrize(
    "world", [m._LOCK, _SCOPED_LOCK], ids=["repository-lock", "scoped-vendor-lock"], indirect=True
)
def test_publish_signed_lock_only_and_repeat(world: World) -> None:
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    pr = m._publish(args, world, plan)
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    head = pr["head"]["sha"]
    assert _git(world.consumer, "diff", "--name-only", "-z", f"{head}^", head) == world.lock + "\0"
    assert m._lock_at(world, _CONSUMER, head).to_mapping() == plan.promoted
    message = _git(world.consumer, "show", "-s", "--format=%B", head)
    assert m._record_from_message(message) == plan.record
    assert "Signed-off-by: Promotion Test <promotion@example.invalid>" in message
    assert not any("graphql" == endpoint for _, endpoint, _ in world.calls)
    m._publish(args, world, m._make_plan(args, world))
    assert (
        sum(method == "POST" and endpoint.endswith("/pulls") for method, endpoint, _ in world.calls)
        == 1
    )


@pytest.mark.parametrize("state", ["BLOCKED", "CLEAN"])
def test_auto_merge_message_and_immediate_merge(world: World, state: str) -> None:
    world.state = state
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world)
    m._publish(args, world, plan)
    if state == "CLEAN":
        assert world.prs[99]["merged"]
        m._verify_remote_commit(world, plan, _CONSUMER, world.main)
        m._publish(args, world, m._make_plan(args, world))
    else:
        saved = world.prs[99]["auto_merge"]
        assert saved["merge_method"] == "squash"
        assert m._record_from_message(saved["commit_message"]) == plan.record
        assert "Signed-off-by:" in saved["commit_message"]


def test_resume_after_upstream_head_moves_retains_snapshot(world: World) -> None:
    args = world.args(publish=True)
    original = m._make_plan(args, world)
    m._publish(args, world, original)
    changed = world.get(f"repos/{_UPSTREAM}/pulls/4829")
    changed["head"]["sha"] = "b" * 40
    world.overrides[f"repos/{_UPSTREAM}/pulls/4829"] = changed
    resumed = m._make_plan(args, world)
    assert resumed.record != original.record
    m._publish(args, world, resumed)
    assert resumed.record == original.record


@pytest.mark.parametrize("merge_path", ["direct", "queue-ready", "queue-waiting"])
def test_bot_attribution_survives_retry_and_squash_merge(
    world: World, merge_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = merge_path != "direct"
    if queued:
        world.overrides[f"repos/{_CONSUMER}/rules/branches/main"] = [
            {"type": "merge_queue", "parameters": {"merge_method": "SQUASH"}}
        ]
        world.state = "CLEAN" if merge_path == "queue-ready" else "BLOCKED"
    args = world.args(publish=True, auto_merge=True)
    original = m._make_plan(args, world)
    provenance = {
        "attribution": {
            world.first: {"method": "same-commit"},
            world.reviewed: {
                "method": "author-assertion",
                "reason": "downstream adaptation",
                "refresh_policy": "retain-until-verified",
            },
        },
        "contributor_metadata": {
            "source_head": "a" * 40,
            "metadata_digest": "b" * 64,
            "pr_author": "contributor",
        },
    }
    original.record.update(provenance)
    m._publish(args, world, original)
    resumed = m._make_plan(args, world)
    resumed.record.update(provenance)
    m._publish(args, world, resumed)
    # Model GitHub completing the already-armed auto-merge asynchronously.
    followup = world.prs[99]
    saved = followup["auto_merge"]
    if queued:
        mutations = [
            payload["query"]
            for _, route, payload in world.calls
            if route == "graphql" and payload["query"].startswith("mutation")
        ]
        assert len(mutations) == 1
        assert "enablePullRequestAutoMerge" in mutations[0]
        assert world.in_queue if merge_path == "queue-ready" else saved
        squash_message = f"{original.title} (#99)\n"
        if merge_path == "queue-ready":
            # A repository can use the editable PR description as the squash body.
            assert "downstream adaptation" in followup["body"]
            squash_message += followup["body"].replace(
                "downstream adaptation", "edited attribution"
            )
    else:
        squash_message = f"{saved['commit_title']}\n\n{saved['commit_message']}\n"
    tree = _git(world.consumer, "rev-parse", f"{followup['head']['sha']}^{{tree}}")
    pre_merge_sha = world.main
    world.main = _git(
        world.consumer,
        "commit-tree",
        tree,
        "-p",
        world.main,
        text=squash_message,
    )
    followup.update(merged=True, merged_at="today", state="closed", merge_commit_sha=world.main)
    if queued:
        if merge_path == "queue-waiting":
            world.queue_removals = [{"reason": "manual", "beforeCommit": {"oid": world.main}}]
            with pytest.raises(ValueError, match="no matching completed queue merge"):
                m._make_plan(args, world)
        world.queue_removals = [{"reason": "merged", "beforeCommit": {"oid": pre_merge_sha}}]
        with pytest.raises(ValueError, match="no matching completed queue merge"):
            m._make_plan(args, world)
        world.queue_removals[0]["beforeCommit"]["oid"] = world.main
    if merge_path == "direct":
        api = world.api

        def unavailable(
            endpoint: str, *, method: str = "GET", payload: dict | None = None
        ) -> dict | list:
            if endpoint == "graphql" and payload and "timelineItems" in payload["query"]:
                raise RuntimeError("HTTP 503")
            return api(endpoint, method=method, payload=payload)

        with monkeypatch.context() as offline:
            offline.setattr(world, "api", unavailable)
            with pytest.raises(RuntimeError, match="Cannot read queue history.*Retry.*HTTP 503"):
                m._make_plan(args, world)
    key = (original.base_branch, original.branch)
    assert world.verified_followups[key] == followup["node_id"]
    completed = m._make_plan(args, world)
    assert completed.completed_pr["merged"]
    assert key not in world.verified_followups
    assert completed.record == original.record
    if queued:
        endpoint = f"repos/{_CONSUMER}/commits/{world.main}"
        landed = world.get(endpoint)
        landed["files"].append({"filename": "unexpected.py"})
        world.overrides[endpoint] = landed
        with pytest.raises(ValueError, match="change only the vendor lock"):
            m._make_plan(args, world)


def test_scoped_attribution_preserves_excluded_tail_during_promotion_and_recovery(
    world: World,
) -> None:
    upstream = world.get(f"repos/{_UPSTREAM}/pulls/4829")
    paired_head = world.reviewed
    _write(world.source, "tests/test_kernel.py", "# downstream tests only\n")
    world.reviewed = _commit(world.source, "excluded test changes")
    assert (
        m.vendor.main(
            [
                "--lock",
                str(world.consumer / m._LOCK),
                "pin",
                _VENDOR,
                "--commit",
                world.reviewed,
                "--repo",
                str(world.source),
            ]
        )
        == 0
    )
    _git(world.consumer, "add", "-A")
    _git(world.consumer, "commit", "-q", "--amend", "-s", "-m", "include tests-only source commit")
    world.merged = _git(world.consumer, "rev-parse", "HEAD")
    world.main = world.merged
    world.overrides[f"repos/{_UPSTREAM}/pulls/4829"] = upstream
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world, auto_match=True)
    assert plan.record["attribution_scope"] == {"source": "prims_ts", "include": ["**/*.py"]}
    assert plan.record["attribution"][world.reviewed] == {
        "method": "outside-vendor-scope",
        "refresh_policy": "retain",
    }
    unpaired, paired = plan.record["changes"]
    assert unpaired["commits"] == [world.reviewed]
    assert unpaired["upstream_pr"] is None
    assert unpaired["refresh_policy"] == "retain"
    assert paired["commits"] == [world.first, paired_head]
    assert paired["upstream_pr"] == f"https://github.com/{_UPSTREAM}/pull/4829"
    m._validate_snapshot(plan.record, _UPSTREAM)
    m._publish(args, world, plan)
    saved = world.prs[99]["auto_merge"]
    assert m._record_from_message(saved["commit_message"]) == plan.record
    assert "outside the lock-selected scope" in world.prs[99]["body"]
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    assert not (args.worktree / "vendored/prims_ts/test_kernel.py").exists()
    # Recovery must use the durable, lock-bound scope, not mutable PR metadata.
    upstream["head"]["sha"] = "b" * 40
    recovered = m._plan_identity(args, world)
    assert m._recover_plan(args, world, recovered)
    assert recovered.record == plan.record
    m._publish(args, world, recovered)
    assert len(world.prs) == 1


def test_similarity_provenance_survives_publication_and_recovery(world: World) -> None:
    original_head = world.reviewed
    additions = [f"VALUE_{index} = {index}\n" for index in range(16)]
    _write(world.source, "prims_ts/kernel.py", "VALUE = 3\n" + "".join(additions))
    world.reviewed = _commit(world.source, "downstream source update")
    _git(world.source, "checkout", "-q", "-b", "upstream-adapted", original_head)
    _write(
        world.source, "prims_ts/kernel.py", "VALUE = 3\n" + "".join(additions[:-1]) + "adapted\n"
    )
    upstream_head = _commit(world.source, "upstream equivalent with adaptation")
    _git(world.source, "checkout", "-q", "main")
    upstream = world.get(f"repos/{_UPSTREAM}/pulls/4829")
    upstream["head"]["sha"] = upstream_head
    world.overrides[f"repos/{_UPSTREAM}/pulls/4829"] = upstream
    _write(world.consumer, "vendored/prims_ts/kernel.py", "VALUE = 3\n" + "".join(additions))
    assert (
        m.vendor.main(
            [
                "--lock",
                str(world.consumer / m._LOCK),
                "pin",
                _VENDOR,
                "--commit",
                world.reviewed,
                "--repo",
                str(world.source),
            ]
        )
        == 0
    )
    _git(world.consumer, "add", "-A")
    _git(world.consumer, "commit", "-q", "--amend", "-s", "-m", "merged source update")
    world.merged = _git(world.consumer, "rev-parse", "HEAD")
    world.main = world.merged
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world, auto_match=True)
    evidence = plan.record["attribution"][world.reviewed]
    assert evidence["method"] == "similar-edits"
    assert evidence["similarity"] == 0.95
    assert evidence["similarity_threshold"] == 0.9
    assert evidence["refresh_policy"] == "retain-until-verified"
    assert evidence["comparison"]["upstream_head"] == upstream_head
    m._publish(args, world, plan)
    saved = world.prs[99]["auto_merge"]
    assert m._record_from_message(saved["commit_message"]) == plan.record
    upstream["head"]["sha"] = "b" * 40
    recovered = m._plan_identity(args, world)
    assert m._recover_plan(args, world, recovered)
    assert recovered.record == plan.record
    m._publish(args, world, recovered)
    assert len(world.prs) == 1


@pytest.mark.parametrize(
    "scope",
    [
        {"source": "different", "include": ["**/*.py"]},
        {"source": "prims_ts", "include": ["*.py"]},
        {"source": "prims_ts"},
    ],
)
def test_recovery_rejects_mismatched_attribution_scope(world: World, scope: dict) -> None:
    args = world.args()
    record = m._make_plan(args, world).record
    record["attribution_scope"] = scope
    with pytest.raises(ValueError, match="attribution scope"):
        m._adopt_record(m._plan_identity(args, world), m._record_text(record))


def test_non_main_consumer_and_upstream_branches(world: World) -> None:
    world.base_branch = "release/next"
    world.upstream_branch = "develop"
    source = world.get(f"repos/{_CONSUMER}/pulls/17")
    source["base"]["ref"] = world.base_branch
    upstream = world.get(f"repos/{_UPSTREAM}/pulls/4829")
    upstream["base"]["ref"] = world.upstream_branch
    world.overrides[f"repos/{_CONSUMER}/pulls/17"] = source
    world.overrides[f"repos/{_UPSTREAM}/pulls/4829"] = upstream
    world.overrides[f"repos/{_CONSUMER}/rules/branches/{world.base_branch}"] = []
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world)
    m._publish(args, world, plan)
    assert plan.record["consumer_base"] == "release/next"
    assert plan.record["upstream_branch"] == "develop"
    creates = [
        payload
        for method, endpoint, payload in world.calls
        if method == "POST" and endpoint.endswith("/pulls")
    ]
    assert creates[0]["base"] == "release/next"


@pytest.mark.parametrize(
    "content",
    ["vendors: [", "schema_version: 1\nvendors: &v {toy: *v}", "schema_version: 1\nvendors: []"],
)
def test_malformed_remote_lock_is_actionable(world: World, content: str) -> None:
    world.overrides[f"repos/{_CONSUMER}/contents/{m._LOCK}?ref={world.merged}"] = {
        "encoding": "base64",
        "content": base64.b64encode(content.encode()).decode(),
    }
    with pytest.raises(ValueError):
        m._lock_document_at(world, _CONSUMER, world.merged)


def test_remote_lock_accepts_github_wrapped_base64(world: World) -> None:
    endpoint = f"repos/{_CONSUMER}/contents/{m._LOCK}?ref={world.merged}"
    response = world.get(endpoint)
    original = m._lock_document_at(world, _CONSUMER, world.merged)
    encoded = response["content"]
    response["content"] = "\n".join(encoded[i : i + 60] for i in range(0, len(encoded), 60)) + "\n"
    world.overrides[endpoint] = response
    assert m._lock_document_at(world, _CONSUMER, world.merged) == original


def test_resume_after_push_before_pr_creation(world: World) -> None:
    args = world.args(publish=True)
    world.fail_create = True
    with pytest.raises(RuntimeError, match="creation failure"):
        m._publish(args, world, m._make_plan(args, world))
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    world.fail_create = False
    m._publish(args, world, m._make_plan(args, world))
    assert len(world.prs) == 1


def test_auto_merge_tampering_disables_request(world: World) -> None:
    world.tamper_auto = True
    args = world.args(publish=True, auto_merge=True)
    with pytest.raises(ValueError, match="verification failed"):
        m._publish(args, world, m._make_plan(args, world))
    assert world.prs[99]["auto_merge"] is None


@pytest.mark.parametrize("already_armed", [True, False], ids=["pending-before", "queued-after"])
def test_changed_followup_head_cancels_queue_request(
    world: World, monkeypatch: pytest.MonkeyPatch, already_armed: bool
) -> None:
    world.overrides[f"repos/{_CONSUMER}/rules/branches/main"] = [
        {"type": "merge_queue", "parameters": {"merge_method": "SQUASH"}}
    ]
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    pr = m._publish(args, world, plan)
    live = world.prs[pr["number"]]
    if already_armed:
        live["auto_merge"] = {"enabled_by": {"login": "maintainer"}}
        live["head"]["sha"] = "b" * 40
    else:
        world.state = "CLEAN"
        api = world.api

        def change_after_request(
            endpoint: str, *, method: str = "GET", payload: dict | None = None
        ) -> dict | list:
            response = api(endpoint, method=method, payload=payload)
            if world.in_queue:
                live["head"]["sha"] = "b" * 40
            return response

        monkeypatch.setattr(world, "api", change_after_request)
    with pytest.raises(ValueError, match="head changed"):
        m._arm_auto_merge(world, plan, pr, "")
    assert live["auto_merge"] is None and not world.in_queue


@pytest.mark.parametrize("queued", [False, True], ids=["pending-enters-queue", "already-queued"])
def test_poll_disarms_rejected_open_followup(
    world: World, monkeypatch: pytest.MonkeyPatch, queued: bool
) -> None:
    world.overrides[f"repos/{_CONSUMER}/rules/branches/main"] = [
        {"type": "merge_queue", "parameters": {"merge_method": "SQUASH"}}
    ]
    world.state = "CLEAN" if queued else "BLOCKED"
    with contextlib.closing(b.Store(":memory:")) as store:
        monitor = b.Monitor(_bot_args(world, publish=True), world, store)
        monitor.poll()
        followup = world.prs[99]
        assert world.in_queue if queued else followup["auto_merge"]
        checkpoint = len(world.calls)
        monitor.poll()
        assert not world.writes_since(checkpoint)
        # A new commit adds an unrelated file on top of the verified follow-up.
        worktree = world.root / f"promotion-17-{world.reviewed[:12]}"
        _write(worktree, "unexpected.py", "value = 1\n")
        followup["head"]["sha"] = _commit(worktree, "unrelated change")
        monitor.args.publish = False
        monitor.poll()
        assert "change only the vendor lock" in store.get("problem:17")
        assert not world.writes_since(checkpoint)
        assert world.in_queue if queued else followup["auto_merge"]

        api = world.api

        def moved_to_queue(
            endpoint: str, *, method: str = "GET", payload: dict | None = None
        ) -> dict | list:
            if (
                endpoint == "graphql"
                and payload
                and "disablePullRequestAutoMerge" in payload["query"]
            ):
                world.in_queue = True
                followup["auto_merge"] = None
                raise RuntimeError("Request already entered the queue")
            return api(endpoint, method=method, payload=payload)

        monitor.args.publish = True
        if queued:
            attempts = 0

            def deny_dequeue(
                endpoint: str, *, method: str = "GET", payload: dict | None = None
            ) -> dict | list:
                nonlocal attempts
                if endpoint == "graphql" and payload and "dequeuePullRequest" in payload["query"]:
                    attempts += 1
                    raise RuntimeError("Permission denied")
                return api(endpoint, method=method, payload=payload)

            with monkeypatch.context() as denied:
                denied.setattr(world, "api", deny_dequeue)
                monitor.poll()
            problem = store.get("problem:17")
            assert (
                "change only the vendor lock" in problem
                and "Cannot confirm cancellation" in problem
            )
            assert "Permission denied" in problem and world.in_queue and attempts == 3
        monkeypatch.setattr(world, "api", moved_to_queue)
        monitor.poll()
        assert "change only the vendor lock" in store.get("problem:17")
        assert followup["auto_merge"] is None and not world.in_queue
        writes = world.writes_since(checkpoint)
        assert len(writes) == 1 and "dequeuePullRequest" in writes[0][2]["query"]


@pytest.mark.parametrize("field,value", [("merged", False), ("base", {"ref": "release"})])
def test_unmerged_or_wrong_base_rejected(world: World, field: str, value: object) -> None:
    endpoint = f"repos/{_CONSUMER}/pulls/17"
    changed = world.get(endpoint)
    changed[field] = value
    world.overrides[endpoint] = changed
    with pytest.raises(ValueError, match="already merged"):
        m._make_plan(world.args(), world)


def _advance_canonical(world: World) -> str:
    _write(world.source, "prims_ts/kernel.py", "VALUE = 4\n")
    tip = _commit(world.source, "new canonical update")
    _git(world.canonical, "fetch", "-q", str(world.source), tip)
    _git(world.canonical, "update-ref", "refs/heads/trtllm-prims-ts-dev", tip)
    return tip


@pytest.mark.parametrize("tip_kind", ["previous", "intermediate", "reviewed"])
def test_promotion_accepts_live_tip_contained_in_reviewed_pin(world: World, tip_kind: str) -> None:
    tip = {"previous": world.previous, "intermediate": world.first, "reviewed": world.reviewed}[
        tip_kind
    ]
    _git(world.canonical, "update-ref", "refs/heads/trtllm-prims-ts-dev", tip)
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    m._publish(args, world, plan)
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    assert world.prs[99]["base"]["ref"] == "main"


def test_plan_rejects_tip_newer_than_pinned_source(world: World) -> None:
    tip = _advance_canonical(world)
    with pytest.raises(m.Diagnostic, match="latest canonical branch tip") as failure:
        m._make_plan(world.args(), world)
    assert tip in failure.value.problem
    assert world.reviewed in failure.value.problem
    assert "consumer lock" in failure.value.action
    assert not any(method != "GET" for method, _, _ in world.calls)


def test_plan_checks_live_tip_before_and_after_attribution(world: World) -> None:
    m._make_plan(world.args(), world)
    endpoint = "repos/maintainer/flashinfer/git/ref/heads/trtllm-prims-ts-dev"
    checks = [index for index, (_, route, _) in enumerate(world.calls) if route == endpoint]
    attribution = next(
        index
        for index, (_, route, _) in enumerate(world.calls)
        if route == f"repos/{_UPSTREAM}/pulls/4829"
    )
    assert len(checks) == 2
    assert checks[0] < attribution < checks[1]


def test_canonical_rewind_is_operator_error(world: World) -> None:
    _git(world.canonical, "update-ref", "refs/heads/trtllm-prims-ts-dev", world.upstream)
    with pytest.raises(RuntimeError, match="Canonical branch no longer contains"):
        m._make_plan(world.args(), world)
    assert not any(method != "GET" for method, _, _ in world.calls)


def test_tip_advance_during_preparation_blocks_all_remote_writes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    prepare = m._prepare_commit

    def advance(*arguments):
        result = prepare(*arguments)
        _advance_canonical(world)
        return result

    monkeypatch.setattr(m, "_prepare_commit", advance)
    with pytest.raises(m.Diagnostic, match="latest canonical branch tip"):
        m._publish(args, world, plan)
    assert not any(method != "GET" for method, _, _ in world.calls)
    assert not any(call[0] == "push" for call in world.git_calls)


def test_manual_promotion_rejects_pin_not_on_upstream_branch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = m._plan_identity(world.args(), world)
    plan.reviewed = dataclasses.replace(
        plan.reviewed, url=f"https://github.com/{_UPSTREAM}.git", branch="main"
    )
    monkeypatch.setattr(m, "_plan_identity", lambda *args: plan)
    with pytest.raises(m.Diagnostic, match="not reachable"):
        m._make_plan(world.args(), world)
    assert not any(method != "GET" for method, _, _ in world.calls)


def _pin_upstream(world: World, *, branch: str = "main") -> None:
    """Make the source update pin upstream directly, preserving the canonical parent."""
    _write(
        world.consumer,
        "vendored/prims_ts/kernel.py",
        _git(world.source, "show", f"{world.reviewed}:prims_ts/kernel.py") + "\n",
    )
    assert (
        m.vendor.main(
            [
                "--lock",
                str(world.consumer / m._LOCK),
                "pin",
                _VENDOR,
                "--url",
                f"https://github.com/{_UPSTREAM}.git",
                "--branch",
                branch,
                "--commit",
                world.reviewed,
                "--repo",
                str(world.source),
            ]
        )
        == 0
    )
    _git(world.consumer, "add", "-A")
    _git(world.consumer, "commit", "--amend", "-q", "-s", "--no-edit")
    world.merged = world.main = _git(world.consumer, "rev-parse", "HEAD")
    world.upstream = world.reviewed
    world.source_body = "No contributor metadata is necessary for this upstream pin."


def _bot_args(world: World, **kwargs: object) -> argparse.Namespace:
    return world.args(
        workdir=world.root,
        since=None,
        refresh_branch=[],
        migrate_canonical_branch_from=None,
        **kwargs,
    )


@pytest.mark.parametrize("merge_commit", [False, True])
def test_upstream_main_promotes_exact_pin_without_pr_list(world: World, merge_commit: bool) -> None:
    if merge_commit:
        _git(world.source, "switch", "-q", "-c", "side", world.first)
        _write(world.source, "side.txt", "upstream side branch\n")
        _commit(world.source, "side change")
        _git(world.source, "switch", "-q", "main")
        _git(world.source, "merge", "--no-ff", "-q", "-m", "merge upstream side", "side")
        world.reviewed = _git(world.source, "rev-parse", "HEAD")
    _pin_upstream(world)
    _write(world.source, "later.txt", "not in the reviewed pin\n")
    world.upstream = _commit(world.source, "later upstream update")
    args = world.args(upstream_pr=[], publish=True)
    plan = m._make_plan(args, world)
    assert plan.record["version"] == 2
    assert plan.record["source_mode"] == "upstream-main"
    assert plan.record["checked_canonical_tip"] == world.previous
    assert plan.record["upstream_observed_main"] == world.upstream
    assert "changes" not in plan.record
    assert "unpaired_reason" not in plan.record
    m._validate_snapshot(plan.record, _UPSTREAM)
    m._verify_upstream_snapshot(world, plan.record)
    pr = m._publish(args, world, plan)
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    assert (
        _git(world.consumer, "diff", "--name-only", f"{pr['head']['sha']}^", pr["head"]["sha"])
        == m._LOCK
    )
    assert m._lock_at(world, _CONSUMER, pr["head"]["sha"]).to_mapping() == plan.promoted
    assert (
        m._record_from_message(_git(world.consumer, "show", "-s", "--format=%B", pr["head"]["sha"]))
        == plan.record
    )
    assert "Version 2 provenance" in pr["body"]
    assert not any(route.startswith(f"repos/{_UPSTREAM}/pulls/") for _, route, _ in world.calls)


def test_upstream_exception_uses_configured_branch(world: World) -> None:
    world.upstream_branch = "stable"
    _pin_upstream(world, branch="stable")
    plan = m._make_plan(world.args(upstream_pr=[]), world)
    assert plan.record["source_mode"] == "upstream-main"
    assert plan.record["source_branch"] == plan.record["upstream_branch"] == "stable"


def test_temporary_fork_still_requires_linear_history(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    compare = world.compare

    def merged_range(repo, base, head, **kwargs):
        result = compare(repo, base, head, **kwargs)
        if kwargs.get("all_commits"):
            result["commits"][-1]["parents"].append({"sha": world.previous})
        return result

    monkeypatch.setattr(world, "compare", merged_range)
    with pytest.raises(ValueError, match="linear source commit range"):
        m._make_plan(world.args(), world)
    assert all(method == "GET" for method, _, _ in world.calls)


@pytest.mark.parametrize("description_flag", [False, True])
def test_upstream_main_cli_does_not_require_metadata(
    world: World, capfd: pytest.CaptureFixture, description_flag: bool
) -> None:
    _pin_upstream(world)
    world.source_body = "<!-- vendor-promotion:start --> malformed"
    options = ["--from-pr-description"] if description_flag else []
    assert (
        m.main(
            [
                "promote",
                "--vendor",
                _VENDOR,
                "--upstream-repo",
                _UPSTREAM,
                "--source-pr",
                "17",
                "--canonical-repo",
                "maintainer/flashinfer",
                "--canonical-branch",
                "trtllm-prims-ts-dev",
                "--repo",
                str(world.consumer),
                *options,
            ]
        )
        == 0
    )
    assert '"source_mode": "upstream-main"' in capfd.readouterr().out
    assert all(method == "GET" for method, _, _ in world.calls)


@pytest.mark.parametrize(
    "option,value",
    [
        ("upstream_pr", ["4829"]),
        ("unpaired_reason", "downstream-only change"),
        ("unpaired_reason", ""),
        ("map_upstream", ["COMMIT=4829"]),
    ],
)
def test_upstream_main_rejects_explicit_attribution(
    world: World, option: str, value: object
) -> None:
    _pin_upstream(world)
    options = {"upstream_pr": [], option: value}
    with pytest.raises(
        ValueError, match="Remove --upstream-pr, --unpaired-reason, and --map-upstream"
    ):
        m._make_plan(world.args(**options), world)
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not any(call[0] == "push" for call in world.git_calls)


@pytest.mark.parametrize(
    "failure", ["wrong-branch", "not-reachable", "diverged", "selection", "missing-previous"]
)
def test_upstream_main_exception_is_narrow(world: World, failure: str) -> None:
    if failure == "missing-previous":
        world.reviewed = world.upstream
    _pin_upstream(world, branch="release" if failure == "wrong-branch" else "main")
    if failure == "missing-previous":
        # Even if dev equals the reviewed pin, it must retain the previous lock revision.
        _git(world.canonical, "update-ref", "refs/heads/trtllm-prims-ts-dev", world.reviewed)
    elif failure == "not-reachable":
        world.upstream = world.previous
    elif failure == "diverged":
        _git(world.source, "switch", "-q", "--detach", world.previous)
        _advance_canonical(world)
    elif failure == "selection":
        data = m._local_lock_document(world.consumer, m._LOCK)
        data["vendors"][_VENDOR]["include"] = ["kernel.py"]
        _write(world.consumer, m._LOCK, m.yaml.safe_dump(data))
        _git(world.consumer, "add", "-A")
        _git(world.consumer, "commit", "--amend", "-q", "-s", "--no-edit")
        world.merged = world.main = _git(world.consumer, "rev-parse", "HEAD")
    messages = {
        "wrong-branch": "configured branch",
        "not-reachable": "not reachable",
        "diverged": "latest canonical branch tip",
        "selection": "unchanged lock source/include",
        "missing-previous": "does not contain.*latest canonical branch tip and its history",
    }
    with pytest.raises(m.Diagnostic, match=messages[failure]):
        m._make_plan(world.args(upstream_pr=[]), world)
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not any(call[0] == "push" for call in world.git_calls)


def test_upstream_source_reports_all_failed_checks(world: World) -> None:
    _pin_upstream(world, branch="pull/5434/head")
    world.upstream = world.previous
    _git(world.source, "switch", "-q", "--detach", world.previous)
    tip = _advance_canonical(world)
    with pytest.raises(m.Diagnostic) as failure:
        m._make_plan(world.args(upstream_pr=[]), world)
    text = str(failure.value)
    assert text.count("- FAIL") == 3
    assert "- PASS" not in text
    assert "pull/5434/head" in text and "configured branch" in text
    assert "latest canonical branch tip" in text and tip in text
    assert "not reachable" in text and world.upstream in text
    assert f"/compare/{world.reviewed}...{tip}" in text
    assert f"/compare/{world.reviewed}...{world.upstream}" in text
    assert "Temporary fork branch" in text and "rebase" in text
    assert "Changing only the branch field" in text
    assert "vendor-promotion block" in text and "vendor-sources.md" in text
    assert all(method == "GET" for method, _, _ in world.calls)


def test_upstream_source_wrong_branch_does_not_invent_ancestry_failures(world: World) -> None:
    _pin_upstream(world, branch="pull/<script>/head")
    with pytest.raises(m.Diagnostic) as failure:
        m._make_plan(world.args(upstream_pr=[]), world)
    text = str(failure.value)
    assert text.count("- FAIL") == 1 and text.count("- PASS") == 2
    assert "<script>" not in text and "&lt;script&gt;" in text


@pytest.mark.parametrize("contains_dev", [False, True])
def test_upstream_source_compares_dev_history_in_canonical_repository(
    world: World, contains_dev: bool
) -> None:
    if not contains_dev:
        world.reviewed = world.upstream
    _pin_upstream(world)
    upstream = _init(world.root / "upstream-only")
    _git(upstream, "fetch", "-q", str(world.source), world.reviewed)
    world.compare_repositories[_UPSTREAM] = upstream
    world.compare_repositories["maintainer/flashinfer"] = world.canonical
    args = world.args(upstream_pr=[])
    if contains_dev:
        plan = m._make_plan(args, world)
        assert plan.record["checked_canonical_tip"] == world.previous
        assert plan.record["upstream_observed_main"] == world.reviewed
    else:
        with pytest.raises(RuntimeError, match="HTTP 404.*unavailable in flashinfer-ai/flashinfer"):
            world.compare(_UPSTREAM, world.previous, world.reviewed)
        with pytest.raises(m.Diagnostic) as failure:
            m._make_plan(args, world)
        assert "does not contain" in failure.value.problem
        assert failure.value.problem.count("- FAIL") == 1
        assert failure.value.problem.count("- PASS") == 2
        assert "Temporary fork branch" in failure.value.action
    assert all(method == "GET" for method, _, _ in world.calls)


@pytest.mark.parametrize("upstream", [False, True])
def test_merged_bot_reuses_source_check_before_attribution(
    world: World, monkeypatch: pytest.MonkeyPatch, upstream: bool
) -> None:
    if upstream:
        _pin_upstream(world)
    with contextlib.closing(b.Store(":memory:")) as store:
        monitor = b.Monitor(_bot_args(world), world, store)
        feedback = monitor._feedback
        feedback_checks = []

        def checked_feedback(*args, **kwargs):
            endpoint = "repos/maintainer/flashinfer/git/ref/heads/trtllm-prims-ts-dev"
            checks = [index for index, (_, route, _) in enumerate(world.calls) if route == endpoint]
            feedback_checks.append(len(checks))
            if not upstream:
                attribution = next(
                    index
                    for index, (_, route, _) in enumerate(world.calls)
                    if route == f"repos/{_UPSTREAM}/pulls/4829"
                )
                assert checks[0] < attribution < checks[1]
            assert (kwargs["upstream_proof"] is not None) == upstream
            return feedback(*args, **kwargs)

        monkeypatch.setattr(monitor, "_feedback", checked_feedback)
        monitor.inspect(17)
        assert store.get("observation:17")["state"] == "promotion_ready"
    assert feedback_checks == [2]
    assert not world.prs


@pytest.mark.parametrize("movement", ["dev", "upstream"])
def test_upstream_main_rechecks_refs_before_publication(
    world: World, monkeypatch: pytest.MonkeyPatch, movement: str
) -> None:
    _pin_upstream(world)
    args = world.args(upstream_pr=[], publish=True)
    plan = m._make_plan(args, world)
    prepare = m._prepare_commit

    def move_ref(*arguments):
        result = prepare(*arguments)
        if movement == "dev":
            _advance_canonical(world)
        else:
            world.upstream = world.previous
        return result

    monkeypatch.setattr(m, "_prepare_commit", move_ref)
    with pytest.raises(m.Diagnostic):
        m._publish(args, world, plan)
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not any(call[0] == "push" for call in world.git_calls)


@pytest.mark.parametrize("body", ["", "<!-- vendor-promotion:start --> malformed"])
@pytest.mark.parametrize("consumer_base", ["main", "release/1.3"])
def test_open_upstream_main_needs_no_block(
    world: World, monkeypatch: pytest.MonkeyPatch, body: str, consumer_base: str
) -> None:
    _pin_upstream(world)
    world.base_branch = consumer_base
    previous = m._lock_at(world, _CONSUMER, world.base)
    reviewed = m._lock_at(world, _CONSUMER, world.merged)
    endpoint = f"repos/{_CONSUMER}/pulls/17"
    pr = world.get(endpoint)
    pr.update(
        merged=False,
        state="open",
        body=body,
        base={"ref": consumer_base},
        user={"login": "maintainer"},
    )
    world.overrides[endpoint] = pr

    def no_matching(*unused):
        raise AssertionError("Upstream ancestry must not invoke patch/PR matching")

    monkeypatch.setattr(b.metadata, "resolve", no_matching)
    with contextlib.closing(b.Store(":memory:")) as store:
        monitor = b.Monitor(_bot_args(world, publish=True), world, store)
        monkeypatch.setattr(monitor, "_inputs", lambda source_pr: (previous, reviewed))
        monitor.inspect(17)
        assert store.get("observation:17")["state"] == "metadata_valid"
    assert "Upstream-main source ancestry is valid" in world.source_comments[0]["body"]
    assert "No vendor-promotion metadata" in world.source_comments[0]["body"]
    assert not world.prs


def test_upstream_main_rechecks_dev_before_valid_feedback(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_upstream(world)
    previous = m._lock_at(world, _CONSUMER, world.base)
    reviewed = m._lock_at(world, _CONSUMER, world.merged)
    endpoint = f"repos/{_CONSUMER}/pulls/17"
    pr = world.get(endpoint)
    pr.update(merged=False, state="open", user={"login": "maintainer"})
    world.overrides[endpoint] = pr
    api = world.api
    advanced = False

    def advance(endpoint, **kwargs):
        nonlocal advanced
        result = api(endpoint, **kwargs)
        if endpoint == f"repos/{_UPSTREAM}/git/ref/heads/main" and not advanced:
            _advance_canonical(world)
            advanced = True
        return result

    monkeypatch.setattr(world, "api", advance)
    with contextlib.closing(b.Store(":memory:")) as store:
        monitor = b.Monitor(_bot_args(world, publish=True), world, store)
        monkeypatch.setattr(monitor, "_inputs", lambda source_pr: (previous, reviewed))
        monitor.inspect(17)
        assert store.get("observation:17")["state"] == "blocked"
    assert "latest canonical branch tip" in world.source_comments[0]["body"]
    assert "ancestry is valid" not in world.source_comments[0]["body"]
    assert not world.prs


@pytest.fixture
def review_curl(world: World, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Intercept the review transport while keeping local Git operations real."""
    monkeypatch.setenv("INFERENCE_API_KEY", " test-key ")
    curl = Mock(return_value=subprocess.CompletedProcess(["curl"], 0, "202"))
    run = subprocess.run

    def dispatch(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        if command[0] == "curl":
            env = kwargs.pop("env", None)
            filtered = isinstance(env, dict) and "INFERENCE_API_KEY" not in env
            return curl(command, review_key_filtered=filtered, **kwargs)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", dispatch)
    return curl


@pytest.mark.parametrize("completed", [False, True])
def test_upstream_main_recovers_without_sqlite_and_preserves_proof(
    world: World, completed: bool, review_curl: Mock
) -> None:
    _pin_upstream(world)
    args = world.args(upstream_pr=[], publish=True, auto_merge=True)
    if completed:
        world.state = "CLEAN"
    plan = m._make_plan(args, world)
    m._publish(args, world, plan)
    original_record = copy.deepcopy(plan.record)
    _write(world.source, "later.txt", "upstream advances after promotion\n")
    world.upstream = _commit(world.source, "new upstream tip")
    world.source_body = "<!-- vendor-promotion:start --> invalid edited metadata"
    if completed:
        world.add_closed_release_pr(98)
    world.calls.clear()
    with contextlib.closing(b.Store(":memory:")) as store:
        b.Monitor(_bot_args(world, publish=True), world, store).inspect(17)
        if completed:
            assert store.get("complete:17")
    resumed = m._make_plan(args, world)
    m._publish(args, world, resumed)
    assert review_curl.call_count == 0
    assert resumed.record == original_record
    if completed:
        assert not world.writes_since()
    assert len(world.prs) == (2 if completed else 1)
    assert len(world.comments) == 1
    assert not world.source_comments
    assert not any(route.startswith(f"repos/{_UPSTREAM}/pulls/") for _, route, _ in world.calls)


def test_bot_promotes_merged_upstream_pin_without_metadata(
    world: World, review_curl: Mock, caplog: pytest.LogCaptureFixture
) -> None:
    def timeout_before_ci(command: list[str], *, timeout: int, **_: object) -> None:
        assert not world.comments
        assert world.prs[99]["auto_merge"] is None
        raise subprocess.TimeoutExpired(command, timeout)

    _pin_upstream(world)
    review_curl.side_effect = timeout_before_ci
    with contextlib.closing(b.Store(":memory:")) as store:
        b.Monitor(_bot_args(world, publish=True), world, store).inspect(17)
    assert review_curl.call_count == 1
    request = review_curl.call_args
    command = request.args[0]
    assert command[-1] == "https://tensorrt-llm-review-bot.sc2-paas.nvidia.com/api/review"
    assert json.loads(command[command.index("--data") + 1]) == {"prs": [99]}
    assert "Content-Type: application/json" in command and "@-" in command
    assert "test-key" not in " ".join(command)
    assert request.kwargs["review_key_filtered"]
    assert request.kwargs["input"] == "Authorization: Bearer test-key\n"
    assert request.kwargs["timeout"] == 10
    assert "PR #99: review request failed (TimeoutExpired)" in caplog.text
    pr = world.prs[99]
    record = m._record_from_message(pr["auto_merge"]["commit_message"])
    assert record["version"] == 2
    assert record["promoted"] == world.reviewed
    assert "contributor_metadata" not in record
    assert "changes" not in record
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    assert [item["body"] for item in world.comments] == [m._CI_SKIP_COMMAND]
    assert "No vendor-promotion metadata" in world.source_comments[0]["body"]


@pytest.mark.parametrize("tamper", ["mode", "source", "tip", "upstream", "mixed-version"])
def test_upstream_main_recovery_rejects_tampered_proof(world: World, tamper: str) -> None:
    _pin_upstream(world)
    args = world.args(upstream_pr=[], publish=True)
    plan = m._make_plan(args, world)
    pr = m._publish(args, world, plan)
    record = copy.deepcopy(plan.record)
    if tamper == "mode":
        record["source_mode"] = "temporary-fork"
    elif tamper == "source":
        record["source_url"] = "https://github.com/dev/flashinfer.git"
    elif tamper == "tip":
        record["checked_canonical_tip"] = _advance_canonical(world)
    elif tamper == "upstream":
        record["upstream_observed_main"] = world.previous
    message = m._record_text(record)
    if tamper == "mixed-version":
        message += m._record_text({"version": 1})
    endpoint = f"repos/{_CONSUMER}/commits/{pr['head']['sha']}"
    commit = world.get(endpoint)
    commit["commit"]["message"] = (
        message + "\nSigned-off-by: Promotion Test <promotion@example.invalid>\n"
    )
    world.overrides[endpoint] = commit
    world.calls.clear()
    world.git_calls.clear()
    expected = {
        "mode": "does not describe this source update",
        "source": "does not describe this source update",
        "tip": "ancestry is invalid",
        "upstream": "ancestry is invalid",
        "mixed-version": "Missing or ambiguous",
    }
    with pytest.raises(ValueError, match=expected[tamper]):
        m._recover_plan(args, world, m._plan_identity(args, world))
    assert not world.writes_since()
    assert not any(call[0] == "push" for call in world.git_calls)


def test_upstream_main_still_checks_materialization(world: World) -> None:
    _pin_upstream(world)
    _write(world.consumer, "vendored/prims_ts/kernel.py", "VALUE = 'not in upstream'\n")
    _git(world.consumer, "add", "-A")
    _git(world.consumer, "commit", "--amend", "-q", "-s", "--no-edit")
    world.merged = world.main = _git(world.consumer, "rev-parse", "HEAD")
    args = world.args(upstream_pr=[], publish=True)
    with pytest.raises(m.vendor.VendorError):
        m._publish(args, world, m._make_plan(args, world))
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not any(call[0] == "push" for call in world.git_calls)


@pytest.mark.parametrize("version", ["0", "02", "3"])
def test_promotion_record_rejects_unsupported_marker_version(version: str) -> None:
    message = m._record_text({"version": 2}).replace("V2", f"V{version}")
    with pytest.raises(ValueError, match="Unsupported"):
        m._record_from_message(message)


def test_promotion_record_rejects_reversed_markers() -> None:
    with pytest.raises(ValueError, match="precedes"):
        m._record_from_message(m._END + "\n" + m._BEGIN + '\n{"version": 1}')


@pytest.mark.parametrize("consumer_base", ["main", "release/1.3"])
@pytest.mark.parametrize(
    "case", ["stale", "diverged", "advance-during-attribution", "contained", "upstream"]
)
def test_open_pr_checks_live_dev_tip_before_valid_feedback(
    world: World, monkeypatch: pytest.MonkeyPatch, consumer_base: str, case: str
) -> None:
    tip = None
    world.base_branch = consumer_base
    args = world.args(publish=True)
    args.workdir = world.root
    args.since = None
    args.refresh_branch = []
    args.migrate_canonical_branch_from = None
    previous = m._lock_at(world, _CONSUMER, world.base)
    reviewed = m._lock_at(world, _CONSUMER, world.merged)
    if case == "upstream":
        reviewed = dataclasses.replace(
            reviewed, url=f"https://github.com/{_UPSTREAM}.git", branch="main"
        )
    endpoint = f"repos/{_CONSUMER}/pulls/17"
    pr = world.get(endpoint)
    pr.update(
        merged=False,
        state="open",
        base={"ref": consumer_base},
        head={"sha": world.merged},
        user={"login": "maintainer"},
    )
    world.overrides[endpoint] = pr
    world.main = world.base
    if case == "diverged":
        _git(world.source, "checkout", "-q", "--detach", world.previous)
    if case in ("stale", "diverged"):
        tip = _advance_canonical(world)
    elif case == "contained":
        _git(world.canonical, "update-ref", "refs/heads/trtllm-prims-ts-dev", world.first)
    matches = []

    def resolve(*arguments):
        matches.append(True)
        if case == "advance-during-attribution":
            _advance_canonical(world)
        return {}, {}

    monkeypatch.setattr(b.metadata, "resolve", resolve)
    with contextlib.closing(b.Store(":memory:")) as store:
        monitor = b.Monitor(args, world, store)
        monkeypatch.setattr(monitor, "_inputs", lambda source_pr: (previous, reviewed))
        monitor.inspect(17)
        message = world.source_comments[0]["body"]
        if case == "contained":
            assert store.get("observation:17")["state"] == "metadata_valid"
            assert "metadata and source attribution are valid" in message
        else:
            assert store.get("observation:17")["state"] == "blocked"
            assert "metadata and source attribution are valid" not in message
            if case == "upstream":
                assert "not reachable" in message
            else:
                assert "latest canonical branch tip" in message
                assert "rebase" in message and "scripts/vendor/manage.py" in message
            if case in ("stale", "diverged"):
                assert tip in message
    assert bool(matches) == (case in ("contained", "advance-during-attribution"))
    assert not any(call[0] == "push" for call in world.git_calls)


@pytest.mark.parametrize("target", ["main", "canonical"])
def test_concurrent_updates_block_before_publication(world: World, target: str) -> None:
    plan = m._make_plan(world.args(), world)
    if target == "main":
        world.main = world.base
    else:
        _advance_canonical(world)
    with pytest.raises(ValueError, match="superseded|latest canonical branch tip"):
        m._publish(world.args(publish=True), world, plan)
    assert not any(method != "GET" for method, _, _ in world.calls)
    assert not any(args[0] == "push" for args in world.git_calls)


def test_divergent_source_rejected(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    original = world.compare

    def divergent(*args: object, **kwargs: object) -> dict:
        result = original(*args, **kwargs)
        result["merge_base_commit"]["sha"] = world.upstream
        return result

    monkeypatch.setattr(world, "compare", divergent)
    with pytest.raises(ValueError, match="not a fast-forward"):
        m._make_plan(world.args(), world)


def test_upstream_closed_unmerged_rejected(world: World) -> None:
    endpoint = f"repos/{_UPSTREAM}/pulls/4829"
    changed = world.get(endpoint)
    changed.update(state="closed", merged=False)
    world.overrides[endpoint] = changed
    with pytest.raises(ValueError, match="Upstream PR"):
        m._make_plan(world.args(), world)


@pytest.mark.parametrize("setting", ["auto", "squash", "queue"])
def test_unsupported_auto_merge_settings_fail_before_push(world: World, setting: str) -> None:
    if setting == "queue":
        world.overrides[f"repos/{_CONSUMER}/rules/branches/main"] = [{"type": "merge_queue"}]
    else:
        data = world.get(f"repos/{_CONSUMER}")
        data[f"allow_{'auto_merge' if setting == 'auto' else 'squash_merge'}"] = False
        world.overrides[f"repos/{_CONSUMER}"] = data
    args = world.args(publish=True, auto_merge=True)
    with pytest.raises(ValueError, match="allow|SQUASH merge queue"):
        m._publish(args, world, m._make_plan(args, world))
    assert not any(args[0] == "push" for args in world.git_calls)


def test_multiple_upstream_pr_mapping(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m.sys.stdin, "isatty", lambda: False)
    args = world.args(upstream_pr=["4829", "4830"])
    with pytest.raises(ValueError, match="--map-upstream"):
        m._make_plan(args, world)
    args.map_upstream = [f"{world.first}=4829", f"{world.reviewed}=4830"]
    plan = m._make_plan(args, world)
    assert [group["commits"] for group in plan.record["changes"]] == [
        [world.first],
        [world.reviewed],
    ]


@pytest.mark.parametrize("mapping", ["1234567=4829", "bad=4829", "abcdefg=4829"])
def test_bad_mapping_rejected(world: World, mapping: str) -> None:
    with pytest.raises(ValueError, match="invalid"):
        m._make_plan(world.args(map_upstream=[mapping]), world)


def test_modified_vendor_files_block_before_push(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = world.routed_git

    def tamper(repo: Path, *args: str, text: str | None = None) -> str:
        result = original(repo, *args, text=text)
        if args[:2] == ("worktree", "add"):
            _write(world.root / "followup", "vendored/prims_ts/kernel.py", "UNREVIEWED = True\n")
        return result

    monkeypatch.setattr(m, "_git", tamper)
    args = world.args(publish=True)
    with pytest.raises(ValueError, match="outside the vendor lock"):
        m._publish(args, world, m._make_plan(args, world))
    assert not any(args[0] == "push" for args in world.git_calls)


def test_commit_hook_adds_unrelated_file_rejected(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = world.routed_git

    def tamper(repo: Path, *args: str, text: str | None = None) -> str:
        if args[0] == "commit":
            _write(repo, "unrelated.txt", "unexpected hook edit\n")
            _git(repo, "add", "unrelated.txt")
        return original(repo, *args, text=text)

    monkeypatch.setattr(m, "_git", tamper)
    args = world.args(publish=True)
    with pytest.raises(ValueError, match="outside the vendor lock"):
        m._publish(args, world, m._make_plan(args, world))
    assert not any(args[0] == "push" for args in world.git_calls)


@pytest.mark.parametrize(
    "value",
    [
        "http://github.com/user/repo",
        "https://token@github.com/a/b",
        "file:///tmp/source",
        "https://example.com/a/b",
    ],
)
def test_non_github_or_credential_urls_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="credential-free"):
        m._repo_name(value)


@pytest.mark.parametrize("suffix", ["", "/", ".git"])
def test_github_repo_url_parsing(suffix: str) -> None:
    assert m._repo_name(f"https://github.com/owner/repo{suffix}") == "owner/repo"


@pytest.mark.parametrize(
    "flags,message",
    [
        (["--auto-merge"], "require --publish"),
        (["--wait"], "require --publish"),
        (["--timeout", "0"], "--timeout must be positive"),
        (
            ["--lock", "models/demo/vendor_sources.lock.yaml"],
            "--lock must be <scope>/3rdparty/vendor_sources.lock.yaml",
        ),
    ],
)
def test_cli_invalid_flags(flags: list[str], message: str, capfd: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as raised:
        m.main(
            [
                "promote",
                "--vendor",
                _VENDOR,
                "--upstream-repo",
                _UPSTREAM,
                "--canonical-branch",
                "trtllm-prims-ts-dev",
                "--source-pr",
                "17",
                "--canonical-repo",
                "maintainer/flashinfer",
                "--upstream-pr",
                "4829",
                *flags,
            ]
        )
    assert raised.value.code == 2
    assert message in capfd.readouterr().err


def test_command_preserves_identity_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    key_filtered = "INFERENCE_API_KEY" not in m.vendor._git_environment(isolated=False)
    assert key_filtered
    monkeypatch.setenv("GH_CONFIG_DIR", "/tmp/test-gh-config")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Real Maintainer")
    monkeypatch.setenv("GIT_DIR", "/unrelated/git")
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        env = kwargs["env"]
        assert env["GH_CONFIG_DIR"] == "/tmp/test-gh-config"
        assert env["GIT_AUTHOR_NAME"] == "Real Maintainer"
        filtered = {"INFERENCE_API_KEY", "GIT_DIR", "GIT_LITERAL_PATHSPECS"}.isdisjoint(env)
        assert filtered
        if command[0] == "git":
            assert env["GIT_LFS_SKIP_SMUDGE"] == "1"
        shell_passed = "shell" in kwargs
        assert not shell_passed
        return subprocess.CompletedProcess(command, 0, "ok\n", "")

    monkeypatch.setattr(m.subprocess, "run", run)
    assert m._run(["git", "status"]) == "ok"
    assert m._run(["gh", "api", "user"]) == "ok"


def test_metadata_missing_and_duplicate_rejected() -> None:
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        m._record_from_message("ordinary commit")
    record = m._record_text({"version": 1})
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        m._record_from_message(record + record)


def test_compare_paginates_all_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = object.__new__(World)

    def get(endpoint: str) -> dict:
        page = int(endpoint.rsplit("=", 1)[1])
        return {"total_commits": 101, "commits": list(range(100)) if page == 1 else [100]}

    monkeypatch.setattr(gh, "get", get)
    result = m.GitHub.compare(gh, "a/b", "a" * 40, "b" * 40, all_commits=True)
    assert result["commits"] == list(range(101))


def test_existing_auto_merge_is_not_reenabled(world: World) -> None:
    args = world.args(publish=True, auto_merge=True)
    m._publish(args, world, m._make_plan(args, world))
    m._publish(args, world, m._make_plan(args, world))
    enables = [
        payload
        for _, endpoint, payload in world.calls
        if endpoint == "graphql" and "enablePullRequestAutoMerge" in payload["query"]
    ]
    assert len(enables) == 1


def test_remote_lock_cannot_change_other_vendor_entries(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    pr = m._publish(args, world, plan)
    original = m._lock_document_at

    def tampered(gh: m.GitHub, repo: str, sha: str) -> dict:
        data = original(gh, repo, sha)
        if sha == pr["head"]["sha"]:
            data["vendors"]["unexpected"] = {}
        return data

    monkeypatch.setattr(m, "_lock_document_at", tampered)
    with pytest.raises(ValueError, match="branch/URL-only"):
        m._verify_remote_commit(world, plan, _CONSUMER, pr["head"]["sha"])


def test_unmerged_parent_cannot_hide_unrelated_commits(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    pr = m._publish(args, world, plan)
    original = world.compare

    def unrelated(repo: str, base: str, head: str, **kwargs: object) -> dict:
        result = original(repo, base, head, **kwargs)
        if repo == _CONSUMER:
            result["merge_base_commit"]["sha"] = world.base
        return result

    monkeypatch.setattr(world, "compare", unrelated)
    with pytest.raises(ValueError, match="not on the consumer base branch"):
        m._verify_remote_commit(world, plan, _CONSUMER, pr["head"]["sha"])


def test_wait_checks_final_commit(world: World) -> None:
    world.state = "CLEAN"
    args = world.args(publish=True, auto_merge=True, wait=True)
    m._publish(args, world, m._make_plan(args, world))
    assert world.prs[99]["merged"]


def test_wait_timeout_preserves_enabled_auto_merge(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([0, 2])
    monkeypatch.setattr(m.time, "monotonic", lambda: next(ticks))
    args = world.args(publish=True, auto_merge=True, wait=True, timeout=1)
    with pytest.raises(TimeoutError, match="still pending"):
        m._publish(args, world, m._make_plan(args, world))
    assert world.prs[99]["auto_merge"]


def test_wait_dequeues_changed_head(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.overrides[f"repos/{_CONSUMER}/rules/branches/main"] = [
        {"type": "merge_queue", "parameters": {"merge_method": "SQUASH"}}
    ]
    world.state = "CLEAN"
    args = world.args(publish=True, auto_merge=True, wait=True)

    get = world.get

    def changed_on_wait(endpoint: str) -> dict:
        if world.in_queue and endpoint == f"repos/{_CONSUMER}/pulls/99":
            assert world.prs[99]["auto_merge"] is None
            world.prs[99]["head"]["sha"] = "b" * 40
        return get(endpoint)

    monkeypatch.setattr(world, "get", changed_on_wait)
    with pytest.raises(ValueError, match="changed while waiting"):
        m._publish(args, world, m._make_plan(args, world))
    assert not world.in_queue


def test_source_fetch_uses_reviewed_sha_when_no_local_checkout(world: World) -> None:
    args = world.args(publish=True, source_repo=None)
    m._publish(args, world, m._make_plan(args, world))
    assert any(args[0] == "fetch" and args[-1] == world.reviewed for args in world.git_calls)


def test_incomplete_local_worktree_is_preserved(world: World) -> None:
    args = world.args(publish=True)
    args.worktree.mkdir()
    marker = args.worktree / "important.txt"
    marker.write_text("preserve\n")
    with pytest.raises((RuntimeError, AssertionError)):
        m._publish(args, world, m._make_plan(args, world))
    assert marker.read_text() == "preserve\n"


def test_unpaired_promotion_publishes_and_resumes(world: World) -> None:
    args = world.args(
        publish=True, upstream_pr=[], unpaired_reason="No upstream PR for the DSL API migration."
    )
    plan = m._make_plan(args, world)
    change = plan.record["changes"][0]
    assert change["upstream_pr"] is None
    assert change["upstream_head"] is None
    assert change["refresh_policy"] == "retain"
    assert change["unpaired_reason"] == args.unpaired_reason
    assert change["commits"] == [world.first, world.reviewed]
    m._publish(args, world, plan)
    m._publish(args, world, m._make_plan(args, world))
    assert len(world.prs) == 1
    assert "Some source commits have no paired upstream PR" in world.prs[99]["body"]
    assert not any(f"repos/{_UPSTREAM}/pulls/" in call[1] for call in world.calls)
    changed = copy.deepcopy(plan.record)
    changed["changes"][0]["refresh_policy"] = "drop"
    with pytest.raises(ValueError, match="reason/policy"):
        m._adopt_record(plan, m._record_text(changed))


@pytest.mark.parametrize(
    "options",
    [
        {"upstream_pr": [], "unpaired_reason": None},
        {"upstream_pr": [], "unpaired_reason": "  "},
        {"upstream_pr": ["4829"], "unpaired_reason": "No pairing"},
        {"upstream_pr": [], "unpaired_reason": "No pairing", "map_upstream": ["abcdef0=4829"]},
    ],
)
def test_unpaired_options_require_explicit_unambiguous_reason(world: World, options: dict) -> None:
    with pytest.raises(ValueError, match="unpaired-reason"):
        m._make_plan(world.args(**options), world)
    # Repository identity must be read to determine whether attribution is required.
    assert all(method == "GET" for method, _, _ in world.calls)


@pytest.mark.parametrize("same_fork", [False, True])
def test_canonical_branch_name_on_developer_fork(world: World, same_fork: bool) -> None:
    lock = world.consumer / m._LOCK
    text = lock.read_text().replace("branch: tmp-fix", "branch: trtllm-prims-ts-dev")
    if same_fork:
        text = text.replace("github.com/dev/", "github.com/maintainer/")
    lock.write_text(text)
    _git(world.consumer, "add", m._LOCK)
    _git(world.consumer, "commit", "--amend", "--no-edit", "-s")
    world.main = world.merged = _git(world.consumer, "rev-parse", "HEAD")
    args = world.args(publish=True)
    if same_fork:
        with pytest.raises(ValueError, match="temporary branch"):
            m._make_plan(args, world)
        return
    plan = m._make_plan(args, world)
    m._publish(args, world, plan)
    actual = m.vendor._load_lock(args.worktree / m._LOCK).vendors[_VENDOR].to_mapping()
    assert actual == {**plan.reviewed.to_mapping(), "url": plan.previous.url}


def test_unpaired_cli_dry_run(world: World, capfd: pytest.CaptureFixture) -> None:
    assert (
        m.main(
            [
                "promote",
                "--vendor",
                _VENDOR,
                "--upstream-repo",
                _UPSTREAM,
                "--canonical-branch",
                "trtllm-prims-ts-dev",
                "--source-pr",
                "17",
                "--canonical-repo",
                "maintainer/flashinfer",
                "--repo",
                str(world.consumer),
                "--unpaired-reason",
                "No paired upstream PR.",
            ]
        )
        == 0
    )
    assert '"refresh_policy": "retain"' in capfd.readouterr().out
    assert not any(args[0] == "push" for args in world.git_calls)


def test_previous_developer_fork_cannot_become_canonical(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = m._lock_at

    def lock_at(gh: m.GitHub, repo: str, sha: str) -> m.vendor.Vendor:
        entry = original(gh, repo, sha)
        if sha == world.base:
            return dataclasses.replace(entry, url="https://github.com/another-dev/flashinfer.git")
        return entry

    monkeypatch.setattr(m, "_lock_at", lock_at)
    with pytest.raises(ValueError, match="explicit canonical"):
        m._make_plan(world.args(), world)
    assert not any(call[0] == "push" for call in world.git_calls)


@pytest.mark.parametrize("branch", ["tmp-fix", "trtllm-prims-ts-dev-20260910"])
def test_canonical_branch_must_be_explicit_and_match(world: World, branch: str) -> None:
    with pytest.raises(ValueError, match="canonical"):
        m._make_plan(world.args(canonical_branch=branch), world)


def test_completed_promotion_ignores_later_live_state(
    world: World, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    world.state = "CLEAN"
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world)
    m._publish(args, world, plan)
    merged = world.main
    assert f"Squash commit: {merged}" in capfd.readouterr().out
    _git(world.consumer, "switch", "--detach", world.main)
    _write(world.consumer, "later.txt", "later main commit\n")
    world.main = _commit(world.consumer, "later main update")
    world.overrides[f"repos/{_CONSUMER}"] = {"allow_auto_merge": False}
    world.overrides["repos/maintainer/flashinfer/git/ref/heads/trtllm-prims-ts-dev"] = {
        "object": {"sha": "b" * 40}
    }
    world.overrides["repos/dev/flashinfer"] = {}
    world.overrides[f"repos/{_UPSTREAM}/pulls/4829"] = {"state": "closed", "merged": False}
    original_compare = world.compare

    def compare(repo: str, base: str, head: str, **kwargs: object) -> dict:
        assert repo == _CONSUMER, "Completed retry must not query old source history"
        return original_compare(repo, base, head, **kwargs)

    monkeypatch.setattr(world, "compare", compare)
    world.calls.clear()
    world.git_calls.clear()
    args.source_repo = world.root / "missing-source"
    # An active match on the next page must prevent automatic selection.
    for number in range(100, 200):
        world.add_closed_release_pr(number)
    world.prs[199]["state"] = "open"
    with pytest.raises(ValueError, match="Ambiguous"):
        m._make_plan(args, world)
    world.prs[199]["state"] = "closed"
    resumed = m._make_plan(args, world)
    assert resumed.completed_pr["merge_commit_sha"] == merged
    assert resumed.record == plan.record
    m._publish(args, world, resumed)
    assert not world.writes_since()
    assert not any(call[0] in ("fetch", "push", "commit", "worktree") for call in world.git_calls)
    assert len(world.comments) == 1


@pytest.mark.parametrize(
    "world,phase,main_advances",
    [
        pytest.param(m._LOCK, phase, advances, id=f"{advances}-{phase}")
        for advances in (False, True)
        for phase in ("worktree_created", "before_commit", "after_commit")
    ]
    + [pytest.param(_SCOPED_LOCK, "before_commit", False, id="scoped-vendor-lock-before_commit")],
    indirect=["world"],
)
def test_interrupted_preparation_resumes_without_extra_commits(
    world: World, monkeypatch: pytest.MonkeyPatch, phase: str, main_advances: bool
) -> None:
    def interrupted(repo: Path, *args: str, text: str | None = None) -> str:
        if phase == "before_commit" and args[0] == "commit":
            raise RuntimeError("simulated interruption")
        result = world.routed_git(repo, *args, text=text)
        if (phase == "worktree_created" and args[:2] == ("worktree", "add")) or (
            phase == "after_commit" and args[0] == "commit"
        ):
            raise RuntimeError("simulated interruption")
        return result

    args = world.args(publish=True)
    monkeypatch.setattr(m, "_git", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        m._publish(args, world, m._make_plan(args, world))
    assert not any(call[0] == "push" for call in world.git_calls)
    monkeypatch.setattr(m, "_git", world.routed_git)
    if main_advances:
        _write(world.consumer, "later.txt", "later main commit\n")
        world.main = _commit(world.consumer, "later main update")
    pr = m._publish(args, world, m._make_plan(args, world))
    head = pr["head"]["sha"]
    assert _git(world.consumer, "rev-list", "--count", f"{world.merged}..{head}") == "1"
    assert sum(call[:2] == ("worktree", "add") for call in world.git_calls) == 1
    assert len(world.comments) == 1


@pytest.mark.parametrize("edit", ["tracked", "untracked", "index_only", "index_only_other"])
def test_incomplete_recovery_preserves_unexpected_edits(
    world: World, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    preserved = None

    def interrupted(repo: Path, *args: str, text: str | None = None) -> str:
        if args[0] == "commit":
            raise RuntimeError("simulated interruption")
        return world.routed_git(repo, *args, text=text)

    args = world.args(publish=True)
    monkeypatch.setattr(m, "_git", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        m._publish(args, world, m._make_plan(args, world))
    monkeypatch.setattr(m, "_git", world.routed_git)
    if edit.startswith("index_only"):
        file = m._LOCK if edit == "index_only" else "vendored/prims_ts/kernel.py"
        target = args.worktree / file
        original = target.read_text()
        target.write_text(
            original.replace(world.reviewed, world.previous)
            if edit == "index_only"
            else "preserve this staged edit\n"
        )
        _git(args.worktree, "add", file)
        target.write_text(original)
        preserved = _git(args.worktree, "show", f":{file}")
    else:
        file = "vendored/prims_ts/kernel.py" if edit == "tracked" else "important.txt"
        _write(args.worktree, file, "preserve this edit\n")
    with pytest.raises(ValueError):
        m._publish(args, world, m._make_plan(args, world))
    if edit.startswith("index_only"):
        assert _git(args.worktree, "show", f":{file}") == preserved
    else:
        assert (args.worktree / file).read_text() == "preserve this edit\n"
    assert not any(call[0] == "push" for call in world.git_calls)
    assert _git(args.worktree, "rev-parse", "HEAD") == world.merged


def test_ci_skip_is_exact_once_and_precedes_auto_merge(world: World) -> None:
    args = world.args(publish=True, auto_merge=True)
    m._publish(args, world, m._make_plan(args, world))
    m._publish(args, world, m._make_plan(args, world))
    assert [comment["body"] for comment in world.comments] == [m._CI_SKIP_COMMAND]
    create_index = next(
        i
        for i, (verb, route, _) in enumerate(world.calls)
        if verb == "POST" and route.endswith("/pulls")
    )
    comment_index = next(
        i
        for i, (verb, route, _) in enumerate(world.calls)
        if verb == "POST" and route.endswith("/comments")
    )
    auto_index = next(
        i
        for i, (_, route, payload) in enumerate(world.calls)
        if route == "graphql" and "enablePullRequestAutoMerge" in payload["query"]
    )
    assert create_index < comment_index < auto_index


@pytest.mark.parametrize("after", [False, True])
def test_ci_comment_failure_is_resumable_without_duplicates(world: World, after: bool) -> None:
    world.fail_comment_before = not after
    world.fail_comment_after = after
    args = world.args(publish=True, auto_merge=True)
    with pytest.raises(RuntimeError, match="comment failure"):
        m._publish(args, world, m._make_plan(args, world))
    assert len(world.prs) == 1
    assert not world.prs[99]["auto_merge"]
    world.fail_comment_before = world.fail_comment_after = False
    m._publish(args, world, m._make_plan(args, world))
    assert len(world.comments) == 1
    assert world.prs[99]["auto_merge"]


@pytest.mark.parametrize("same_actor", [False, True])
@pytest.mark.parametrize("retarget", [False, True], ids=["unchanged", "retarget-on-page-two"])
def test_ci_comment_search_paginates_and_checks_author(
    world: World, same_actor: bool, retarget: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.comments = [{"body": "unrelated", "user": {"login": "maintainer"}}] * 100
    world.comments.append(
        {
            "body": m._CI_SKIP_COMMAND,
            "user": {"login": "maintainer" if same_actor else "someone-else"},
        }
    )
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    if retarget:
        api = world.api

        def retarget_on_page_two(endpoint: str, **kwargs: object) -> dict | list:
            result = api(endpoint, **kwargs)
            if endpoint.endswith("/issues/99/comments?per_page=100&page=2"):
                world.prs[99]["base"]["ref"] = "release/other"
            return result

        monkeypatch.setattr(world, "api", retarget_on_page_two)
        with pytest.raises(ValueError, match="closed or changed"):
            m._publish(args, world, plan)
    else:
        m._publish(args, world, plan)
    assert len(world.comments) == (101 if same_actor or retarget else 102)
    assert any("comments?per_page=100&page=2" in route for _, route, _ in world.calls)


@pytest.mark.parametrize("change", ["closed", "head", "base"])
def test_ci_request_rejects_changed_pr(world: World, change: str) -> None:
    world.fail_comment_before = True
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    with pytest.raises(RuntimeError, match="comment failure"):
        m._publish(args, world, plan)
    verified = copy.deepcopy(world.prs[99])
    if change == "closed":
        world.prs[99]["state"] = "closed"
    elif change == "head":
        world.prs[99]["head"]["sha"] = "b" * 40
    else:
        world.prs[99]["base"]["ref"] = "release/other"
    world.calls.clear()
    with pytest.raises(ValueError, match="closed or changed"):
        m._ensure_ci_skip(world, plan, verified)
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not world.comments


def test_auto_merge_rejects_retarget_after_ci_skip(world: World) -> None:
    args = world.args(publish=True)
    plan = m._make_plan(args, world)
    pr = m._publish(args, world, plan)
    world.prs[pr["number"]]["base"]["ref"] = "release/other"
    checkpoint = len(world.calls)
    with pytest.raises(ValueError, match="base changed"):
        m._arm_auto_merge(world, plan, pr, "")
    assert not world.writes_since(checkpoint)


def test_generated_body_passes_repository_checklist(world: World) -> None:
    checker = runpy.run_path(str(_SCRIPTS.parent.parent / ".github/scripts/pr_checklist_check.py"))
    plan = m._make_plan(world.args(), world)
    body = m._pr_body(plan, f"{plan.title}\n\n{m._record_text(plan.record)}")
    assert checker["find_unresolved_tasks"](body) == []
    assert checker["check_pr_checklist_section"](body) == (True, "")
    assert "Required owner reviews and checks completed" not in body
    assert m._CI_SKIP_COMMAND in body
    assert "Automatic GitHub checks" in body


def test_mutating_git_commands_stream_output(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert kwargs["capture_output"] is False
        assert kwargs["env"]["GIT_LFS_SKIP_SMUDGE"] == "1"
        return subprocess.CompletedProcess(command, 0, None, None)

    monkeypatch.setattr(m.subprocess, "run", run)
    assert m._git(Path("/test/repository"), "worktree", "add", "new") == ""
    assert m._git(Path("/test/repository"), "commit", "-s", "-F", "-", text="test") == ""


@pytest.mark.parametrize(
    "world,phase,loss",
    [
        pytest.param(m._LOCK, phase, loss, id=f"{phase}-{loss}")
        for loss in ("sqlite", "workdir")
        for phase in (
            "worktree",
            "stage",
            "commit",
            "branch",
            "canonical",
            "pr",
            "comment",
            "auto_merge",
            "merged",
        )
    ]
    + [pytest.param(_SCOPED_LOCK, "commit", "sqlite", id="scoped-vendor-lock")],
    indirect=["world"],
)
def test_bot_recovers_publication_after_cache_loss(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    loss: str,
) -> None:
    workdir = world.root / "bot-state"
    b._initialize_workdir(workdir)
    args = argparse.Namespace(
        migrate_canonical_branch_from=None,
        refresh_branch=[],
        canonical_repo="maintainer/flashinfer",
        canonical_branch="trtllm-prims-ts-dev",
        fork="maintainer/TensorRT-LLM",
        repo=world.consumer,
        workdir=workdir,
        publish=True,
        since=None,
    )
    database = workdir / b._STATE_FILE
    store = b.Store(database)
    monitor = b.Monitor(args, world, store)
    if phase == "merged":
        world.state = "CLEAN"
    git, api = world.routed_git, world.api

    def crash_git(
        repo: Path,
        *arguments: str,
        text: str | None = None,
        allowed_returncodes: tuple[int, ...] = (0,),
    ) -> str:
        result = git(repo, *arguments, text=text, allowed_returncodes=allowed_returncodes)
        boundary = (
            "worktree"
            if arguments[:2] == ("worktree", "add")
            else "stage"
            if arguments[0] == "update-index"
            else "commit"
            if arguments[0] == "commit"
            else "branch"
            if arguments[:2] == ("push", "https://github.com/maintainer/TensorRT-LLM.git")
            else "canonical"
            if arguments[:2] == ("push", "https://github.com/maintainer/flashinfer.git")
            else None
        )
        if boundary == phase:
            raise RuntimeError("simulated process loss")
        return result

    def crash_api(endpoint: str, *, method: str = "GET", payload: dict | None = None):
        result = api(endpoint, method=method, payload=payload)
        if method == "POST":
            boundary = (
                "pr"
                if endpoint.endswith("/pulls")
                else "comment"
                if endpoint.endswith("/issues/99/comments")
                else phase
                if endpoint == "graphql"
                and payload["query"].startswith("mutation")
                and phase in ("auto_merge", "merged")
                else None
            )
            if boundary == phase:
                raise RuntimeError("simulated process loss")
        return result

    with monkeypatch.context() as crash:
        crash.setattr(m, "_git", crash_git)
        crash.setattr(world, "api", crash_api)
        with pytest.raises(RuntimeError, match="simulated process loss"):
            monitor.inspect(17)
    # Publication of the provenance branch precedes the first canonical mutation.
    if phase == "branch":
        assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.previous
    committed = phase not in ("worktree", "stage")
    expected_head = (
        m._local_branch(world.consumer, m._plan_identity(args=world.args(), gh=world).branch)
        if committed
        else None
    )
    expected_record = (
        m._record_from_message(_git(world.consumer, "show", "-s", "--format=%B", expected_head))
        if committed
        else None
    )
    source_comments = copy.deepcopy(world.source_comments)
    store.close()
    if loss == "sqlite":
        database.unlink()
    else:
        # Preserve the lost directory for assertions; Git's registration now
        # refers to a missing path, as on workdir loss on the same machine.
        workdir.rename(world.root / "lost-bot-state")
    b._initialize_workdir(workdir)

    if committed:
        world.source_body = "Description changed after the durable promotion commit."
        world.overrides[f"repos/{_UPSTREAM}/pulls/4829"] = {"state": "closed", "merged": False}

        def no_rematching(*unused):
            raise AssertionError("Durable promotion must not re-match mutable upstream PRs")

        monkeypatch.setattr(b.metadata, "resolve", no_rematching)

    store = b.Store(database)
    resumed = b.Monitor(args, world, store)
    assert 17 in resumed._discover()  # The merged source PR predates startup by years.
    resumed.poll()
    assert store.get("problem:17") is None
    assert store.get("problem:99") is None
    assert world.source_comments == source_comments
    assert len(world.prs) == len(world.comments) == 1
    assert _git(world.canonical, "rev-parse", "trtllm-prims-ts-dev") == world.reviewed
    pr = world.prs[99]
    if committed:
        assert pr["head"]["sha"] == expected_head
    assert sum(call[0] == "commit" for call in world.git_calls) == 1
    if not pr.get("merged"):
        saved = copy.deepcopy(pr["auto_merge"])
        assert saved["merge_method"] == "squash"
        writes = world.writes_since()
        resumed.inspect(17)
        assert writes == world.writes_since()
        tree = _git(world.consumer, "rev-parse", f"{pr['head']['sha']}^{{tree}}")
        world.main = _git(
            world.consumer,
            "commit-tree",
            tree,
            "-p",
            world.main,
            text=f"{saved['commit_title']}\n\n{saved['commit_message']}\n",
        )
        pr.update(merged=True, merged_at="today", state="closed", merge_commit_sha=world.main)
        resumed.inspect(17)
    assert store.get("complete:17") == pr["html_url"]
    store.close()

    # Even completion markers are only a cache: recover from the squash commit
    # with an entirely new database and unavailable live source/metadata.
    database.unlink()
    world.source_body = "No metadata remains."
    world.overrides["repos/dev/flashinfer"] = {}
    calls_before = len(world.calls)
    store = b.Store(database)
    final = b.Monitor(args, world, store)
    final.inspect(17)
    assert store.get("complete:17") == pr["html_url"]
    assert not world.writes_since(calls_before)
    assert m._lock_at(world, _CONSUMER, world.main).commit == world.reviewed
    if committed:
        assert (
            m._record_from_message(_git(world.consumer, "show", "-s", "--format=%B", world.main))
            == expected_record
        )
    store.close()


@pytest.mark.parametrize("conflict", ["retargeted", "closed-release"])
def test_rejected_followup_stops_recovery_without_creating_another_pr(
    world: World, conflict: str
) -> None:
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world)
    created = Mock()
    m._publish(args, world, plan, on_created=created)
    m._publish(args, world, plan, on_created=created)
    live = world.prs[99]
    live["head"]["sha"] = "b" * 40
    if conflict == "closed-release":
        world.add_closed_release_pr(98)
        reason = "Ambiguous"
        publish_reason = "Ambiguous.*#99"
    else:
        live["base"]["ref"] = "release/other"
        reason = publish_reason = "base changed"
    checkpoint = len(world.calls)
    with pytest.raises(ValueError, match=reason):
        m._recover_plan(world.args(), world, plan)
    assert live["auto_merge"] and not world.writes_since(checkpoint)
    with pytest.raises(ValueError, match=publish_reason):
        m._publish(args, world, plan, on_created=created)
    assert live["auto_merge"] is None
    assert not any(route.endswith("/pulls") for _, route, _ in world.writes_since(checkpoint))
    created.assert_called_once_with(99)


def test_unverified_off_base_pr_is_not_disarmed(world: World) -> None:
    args = world.args(publish=True, auto_merge=True)
    plan = m._make_plan(args, world)
    world.fail_create = True
    with pytest.raises(RuntimeError, match="creation failure"):
        m._publish(args, world, plan)
    world.fail_create = False
    world.api(
        f"repos/{_CONSUMER}/pulls",
        method="POST",
        payload={
            "head": f"maintainer:{plan.branch}",
            "head_repo": "TensorRT-LLM",
            "base": "release/other",
            "body": "Independent release PR",
        },
    )
    world.in_queue = True
    checkpoint = len(world.calls)
    with pytest.raises(ValueError, match=r"#99.*in merge queue"):
        m._recover_plan(args, world, m._plan_identity(args, world))
    assert world.in_queue and not world.writes_since(checkpoint)


@pytest.mark.parametrize("tamper", ["identity", "diff", "dco", "canonical", "closed", "fork"])
def test_recovery_rejects_changed_artifacts_without_writes(world: World, tamper: str) -> None:
    args = world.args(publish=True)
    original = m._make_plan(args, world)
    m._publish(args, world, original)
    pr = world.prs[99]
    endpoint = f"repos/{_CONSUMER}/commits/{pr['head']['sha']}"
    commit = world.get(endpoint)
    if tamper == "identity":
        record = copy.deepcopy(original.record)
        record["promoted"] = "a" * 40
        commit["commit"]["message"] = m._record_text(record)
    elif tamper == "diff":
        commit["files"].append({"filename": "unreviewed.py"})
    elif tamper == "dco":
        commit["commit"]["message"] = m._record_text(original.record)
    elif tamper == "canonical":
        _advance_canonical(world)
    elif tamper == "fork":
        pr["head"]["repo"]["full_name"] = "maintainer/other"
    else:
        pr["state"] = "closed"
    world.overrides[endpoint] = commit
    world.calls.clear()
    world.git_calls.clear()
    with pytest.raises(ValueError):
        m._recover_plan(args, world, m._plan_identity(args, world))
    assert not world.writes_since()
    assert not any(call[0] in ("push", "commit", "worktree") for call in world.git_calls)


def test_bot_cold_recovery_dry_run_and_superseded_history(world: World, review_curl: Mock) -> None:
    args = argparse.Namespace(
        migrate_canonical_branch_from=None,
        refresh_branch=[],
        canonical_repo="maintainer/flashinfer",
        canonical_branch="trtllm-prims-ts-dev",
        fork="maintainer/TensorRT-LLM",
        repo=world.consumer,
        workdir=world.root,
        publish=False,
        since=None,
    )
    # No published operation exists and a later pin has superseded this update.
    world.main = world.base
    world.source_body = "No metadata"
    with contextlib.closing(b.Store(":memory:")) as store:
        b.Monitor(args, world, store).inspect(17)
    assert not world.source_comments
    assert all(method == "GET" for method, _, _ in world.calls)

    world.main = world.merged
    m._publish(world.args(publish=True), world, m._make_plan(world.args(), world))
    world.calls.clear()
    world.git_calls.clear()
    with contextlib.closing(b.Store(":memory:")) as store:
        b.Monitor(args, world, store).inspect(17)
    assert all(method == "GET" for method, _, _ in world.calls)
    assert not world.git_calls
    assert world.prs[99]["auto_merge"] is None
    assert review_curl.call_count == 0
