#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Promote reviewed vendor source revisions; dry-run unless --publish is supplied.

Only Git, gh, and PyYAML are required. GitHub reads and temporary source fetches
are allowed in dry-run; remote writes and consumer worktrees require --publish.
Provenance lives in signed-off commits, not in a separate tracking file.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlencode

import yaml

if __package__:
    from . import manage as vendor
    from .diagnostics import Diagnostic, field, yaml_problem
else:
    import manage as vendor
    from diagnostics import Diagnostic, field, yaml_problem

# The repository lock; --lock selects a scoped vendor lock instead.
_LOCK = "3rdparty/vendor_sources.lock.yaml"
_BEGIN = "----- BEGIN VENDOR PROMOTION V1 -----"
_END = "----- END VENDOR PROMOTION V1 -----"
_SHA = re.compile(r"[0-9a-f]{40}\Z")
_CI_SKIP_COMMAND = '/bot skip --comment "skip CI since no code change"'


def _run(
    command: list[str],
    *,
    cwd: Path | None = None,
    text: str | None = None,
    timeout: int = 300,
    stream: bool = False,
    strip: bool = True,
    binary_output: bool = False,
    allowed_returncodes: tuple[int, ...] = (0,),
) -> str:
    # Do not use manage._run_git here: its synthetic identity is for
    # patch generation. Real promotion commits must use the maintainer's identity.
    env = vendor._subprocess_environment()
    for key in vendor._GIT_LOCAL_ENVIRONMENT_VARIABLES | vendor._GIT_PATHSPEC_ENVIRONMENT_VARIABLES:
        env.pop(key, None)
    env.setdefault("GH_CONFIG_DIR", str(Path.home() / ".config/gh"))
    env.update(GIT_TERMINAL_PROMPT="0", GH_PROMPT_DISABLED="1", GIT_NO_REPLACE_OBJECTS="1")
    if command[0] == "git":
        # Lock-only worktrees need source text, not unrelated LFS assets.
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        input=text.encode() if binary_output and text is not None else text,
        text=not binary_output,
        capture_output=not stream,
        timeout=timeout,
    )
    if result.returncode not in allowed_returncodes:
        detail = (result.stderr or result.stdout or "See streamed output above.").strip()
        raise RuntimeError(f"{command[0]} failed: {detail}")
    output = result.stdout or ""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="surrogateescape")
    return output.strip() if strip else output


def _git(
    repo: Path, *args: str, text: str | None = None, allowed_returncodes: tuple[int, ...] = (0,)
) -> str:
    return _run(
        ["git", "-C", str(repo), *args],
        text=text,
        timeout=1800 if args[:2] == ("worktree", "add") else 300,
        stream=args[:2] == ("worktree", "add") or args[0] in ("fetch", "commit", "push"),
        allowed_returncodes=allowed_returncodes,
    )


class GitHub:
    """Small gh-backed client; respects GH_CONFIG_DIR without handling tokens."""

    def __init__(
        self,
        consumer_repo: str = "NVIDIA/TensorRT-LLM",
        vendor_name: str = "",
        upstream_repo: str = "",
        base_branch: str = "main",
        upstream_branch: str = "main",
        *,
        lock: str = _LOCK,
    ) -> None:
        self.consumer_repo = _repo_name(f"https://github.com/{consumer_repo}")
        self.vendor_name = vendor_name
        self.lock = lock
        self.upstream_repo = upstream_repo
        self.base_branch = base_branch
        self.upstream_branch = upstream_branch
        # Only this session's verified PR identity can authorize cancellation.
        self.verified_followups: dict[tuple[str, str], str] = {}

    def api(
        self, endpoint: str, *, method: str = "GET", payload: dict | None = None
    ) -> dict | list:
        command = ["gh", "api", "--hostname", "github.com", "--method", method, endpoint]
        if payload is not None:
            command += ["--input", "-"]
        result = json.loads(_run(command, text=None if payload is None else json.dumps(payload)))
        if not isinstance(result, (dict, list)):
            raise ValueError(f"Unexpected GitHub response for {endpoint}")
        return result

    def get(self, endpoint: str) -> dict:
        result = self.api(endpoint)
        if not isinstance(result, dict):
            raise ValueError(f"Expected an object from {endpoint}")
        return result

    def optional(self, endpoint: str) -> dict | None:
        try:
            return self.get(endpoint)
        except RuntimeError as error:
            if "HTTP 404" not in str(error):
                raise
            return None

    def compare(self, repo: str, base: str, head: str, *, all_commits: bool = False) -> dict:
        first = self.get(f"repos/{repo}/compare/{base}...{head}?per_page=100&page=1")
        if all_commits:
            count = int(first["total_commits"])
            for page in range(2, (count + 99) // 100 + 1):
                more = self.get(f"repos/{repo}/compare/{base}...{head}?per_page=100&page={page}")
                first["commits"].extend(more["commits"])
            if len(first["commits"]) != count:
                raise ValueError("Incomplete GitHub comparison; refusing partial provenance.")
        return first


def _pages(gh: GitHub, endpoint: str) -> Iterator[dict]:
    """Read all pages of a GitHub list endpoint."""
    separator = "&" if "?" in endpoint else "?"
    page = 1
    while True:
        values = gh.api(f"{endpoint}{separator}per_page=100&page={page}")
        if not isinstance(values, list):
            raise ValueError(f"Expected a list from {endpoint}.")
        yield from values
        if len(values) < 100:
            return
        page += 1


def _sha(value: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"Expected a full immutable commit SHA, got {value!r}.")
    return value


def _repo_name(url: str) -> str:
    match = re.fullmatch(
        r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?/?", url
    )
    if not match:
        raise ValueError(f"Expected a credential-free GitHub repository URL, got {url!r}.")
    return match[1]


def _pr_number(value: str, repo: str) -> int:
    for prefix in (f"https://github.com/{repo}/pull/", f"{repo}#"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"Expected a PR number or PR URL in {repo}: {value!r}.")
    return int(value)


def _lock_document_at(gh: GitHub, repo: str, commit: str) -> dict:
    response = gh.get(f"repos/{repo}/contents/{quote(gh.lock)}?ref={_sha(commit)}")
    if response.get("encoding") != "base64":
        raise ValueError("GitHub did not return the complete vendor lock.")
    try:
        content = base64.b64decode("".join(response["content"].split()), validate=True)
        if any(
            isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
            for token in yaml.scan(content)
        ):
            raise Diagnostic(
                "Vendor lock YAML aliases and anchors are not allowed.",
                f"Replace anchors and aliases with explicit values in `{gh.lock}` and push the PR.",
            )
        data = yaml.load(content, Loader=vendor._UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise Diagnostic(
            f"Invalid vendor lock YAML: {yaml_problem(error)}.",
            f"Correct the YAML at that location in `{gh.lock}`, keeping keys unique and "
            "using spaces for indentation; then push the PR.",
        ) from error
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "vendors"}
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or not isinstance(data["vendors"], dict)
    ):
        raise Diagnostic(
            "Unsupported vendor lock schema.",
            f"In `{gh.lock}`, use only top-level `schema_version: 1` and a `vendors` mapping. "
            "Preserve other vendors' entries and push the corrected file.",
        )
    return data


def _lock_vendors_at(gh: GitHub, repo: str, commit: str) -> dict:
    """Return the vendors in gh.lock at commit; a lock that does not exist has none."""
    try:
        return _lock_document_at(gh, repo, commit)["vendors"]
    except RuntimeError as error:
        if "HTTP 404" not in str(error):
            raise
        return {}


def _lock_at(gh: GitHub, repo: str, commit: str) -> vendor.Vendor:
    vendors = _lock_vendors_at(gh, repo, commit)
    if gh.vendor_name not in vendors:
        raise ValueError(
            f"Vendor {gh.vendor_name!r} is not in `{gh.lock}` at {commit}. "
            "Pass --lock with the lock that defines it; a source update made before the vendor "
            "moved to another lock cannot be promoted."
        )
    return vendor._validate_vendor(gh.vendor_name, vendors[gh.vendor_name])


def _main_sha(gh: GitHub) -> str:
    return _sha(gh.get(f"repos/{gh.consumer_repo}/git/ref/heads/{gh.base_branch}")["object"]["sha"])


def _check_fork(gh: GitHub, repo: str, upstream: str) -> None:
    info = gh.get(f"repos/{repo}")
    if (
        repo.lower() == upstream.lower()
        or info.get("source", {}).get("full_name", "").lower() != upstream.lower()
    ):
        raise Diagnostic(
            f"{field(repo)} must be a personal fork of {field(upstream)}, not upstream itself.",
            "Use a personal fork of the configured upstream repository for publication.",
        )


def _check_source_repo(gh: GitHub, repo: str) -> None:
    try:
        _check_fork(gh, repo, gh.upstream_repo)
    except Diagnostic as error:
        raise Diagnostic(
            error.problem,
            "Create a temporary branch in an upstream fork from the latest canonical dev "
            "branch and apply the intended source changes there. Push it, then use "
            "`scripts/vendor/manage.py` to update the lock URL, branch, SHA, and vendored "
            "snapshot. A broader upstream refresh requires the separate, explicitly "
            "configured maintainer refresh workflow.",
        ) from error


def _is_upstream_main(gh: GitHub, reviewed: vendor.Vendor) -> bool:
    return (
        _repo_name(reviewed.url).lower() == gh.upstream_repo.lower()
        and reviewed.branch == gh.upstream_branch
    )


def _check_selection(previous: vendor.Vendor, reviewed: vendor.Vendor, *, lock: str) -> None:
    if previous.source != reviewed.source or set(previous.include) != set(reviewed.include):
        changed = (["source"] if previous.source != reviewed.source else []) + (
            ["include"] if set(previous.include) != set(reviewed.include) else []
        )
        raise Diagnostic(
            "Automatic attribution requires unchanged lock source/include selection. "
            "Changed fields: " + ", ".join(f"`{name}`" for name in changed) + ".",
            "Separate the selection change into a different PR. In this source-update PR, "
            "restore the canonical `source`/`include` selection in "
            f"`{lock}` and regenerate the vendor snapshot.",
        )


def _check_source(gh: GitHub, previous: vendor.Vendor, reviewed: vendor.Vendor) -> dict | None:
    """Validate live source ancestry; return proof only for the configured upstream branch."""
    repo = _repo_name(reviewed.url)
    if repo.lower() != gh.upstream_repo.lower():
        _check_source_repo(gh, repo)
        _check_canonical_tip(gh, previous, reviewed)
        return None
    _check_selection(previous, reviewed, lock=gh.lock)
    tip = _canonical_tip(gh, previous, reviewed)
    contains_tip = (
        gh.compare(_repo_name(previous.url), tip, reviewed.commit)["merge_base_commit"]["sha"]
        == tip
    )
    contains_previous = (
        gh.compare(_repo_name(previous.url), previous.commit, reviewed.commit)["merge_base_commit"][
            "sha"
        ]
        == previous.commit
    )
    upstream = _sha(gh.get(f"repos/{repo}/git/ref/heads/{gh.upstream_branch}")["object"]["sha"])
    reachable = (
        gh.compare(repo, reviewed.commit, upstream)["merge_base_commit"]["sha"] == reviewed.commit
    )
    branch_matches = _is_upstream_main(gh, reviewed)
    if not (branch_matches and contains_tip and contains_previous and reachable):

        def describe(dev_tip: str, upstream_tip: str) -> Diagnostic:
            checks = [
                f"- {'PASS' if branch_matches else 'FAIL'} — configured branch: "
                f"expected {field(gh.upstream_branch)}, selected {field(reviewed.branch)}.",
                f"- {'PASS' if contains_tip and contains_previous else 'FAIL'} — "
                f"the pin {'contains' if contains_tip and contains_previous else 'does not contain'} "
                f"the latest canonical branch tip and its history: {field(previous.branch)} "
                f"at `{dev_tip}`. [Compare pin → dev](https://github.com/{_repo_name(previous.url)}"
                f"/compare/{reviewed.commit}...{dev_tip}).",
                f"- {'PASS' if reachable else 'FAIL'} — the pin "
                f"{'is reachable' if reachable else 'is not reachable'} from "
                f"{field(repo)} / {field(gh.upstream_branch)} at `{upstream_tip}`. "
                f"[Compare pin → upstream](https://github.com/{repo}"
                f"/compare/{reviewed.commit}...{upstream_tip}).",
            ]
            return Diagnostic(
                "The upstream source cannot be promoted with the current lock.\n\n"
                f"Selected source: {field(repo)} / {field(reviewed.branch)}, "
                f"pin `{reviewed.commit}`.\n\n" + "\n".join(checks),
                "Choose one of these paths:\n\n"
                f"1. **Temporary fork branch:** Fetch {field(previous.url)} / "
                f"{field(previous.branch)}, create or rebase your temporary branch onto its "
                f"latest tip (observed `{dev_tip}`), and apply the intended changes. Test and push "
                "that branch to your fork. Update the consumer lock URL, branch, and commit; "
                "use `scripts/vendor/manage.py` to regenerate and verify the vendored snapshot, "
                "then commit and push the consumer changes. Add the paired upstream PRs in the "
                "PR description's vendor-promotion block (use `unpaired_reason` only when "
                "there genuinely is no upstream PR).\n"
                f"2. **Upstream branch:** Use {field(repo)} / {field(gh.upstream_branch)} "
                "only with a pin that passes all three checks above, then regenerate and "
                "verify the snapshot. This mode does not require an upstream PR list.\n\n"
                "Changing only the branch field or PR metadata cannot fix failed ancestry "
                "checks. Equivalent patches under different SHAs do not establish Git ancestry. "
                "If preserving the dev history is not possible, ask a maintainer for an explicit "
                "refresh rather than replacing the dev branch history. See the "
                f"[vendor update guide](https://github.com/{gh.consumer_repo}/blob/"
                f"{gh.base_branch}/3rdparty/vendor-sources.md).",
            )

        problem = describe(tip, upstream)
        problem.notification_text = str(describe("LATEST_DEV_TIP", "UPSTREAM_TIP"))
        raise problem
    return {
        "promoted": reviewed.commit,
        "upstream_base": previous.commit,
        "checked_canonical_tip": tip,
        "upstream_observed_main": upstream,
    }


def _canonical_tip(gh: GitHub, previous: vendor.Vendor, reviewed: vendor.Vendor) -> str:
    """Read the live dev tip without accepting a rewritten canonical history."""
    repo = _repo_name(previous.url)
    tip = _sha(gh.get(f"repos/{repo}/git/ref/heads/{previous.branch}")["object"]["sha"])
    if tip in (previous.commit, reviewed.commit):
        return tip
    if gh.compare(repo, previous.commit, tip)["merge_base_commit"]["sha"] != previous.commit:
        raise RuntimeError(
            "Canonical branch no longer contains the consumer lock's revision; "
            "a maintainer must inspect the branch history before promotion."
        )
    return tip


def _check_canonical_tip(gh: GitHub, previous: vendor.Vendor, reviewed: vendor.Vendor) -> str:
    """Require the immutable source pin to contain the live canonical branch tip."""
    repo = _repo_name(previous.url)
    tip = _canonical_tip(gh, previous, reviewed)
    if tip in (previous.commit, reviewed.commit):
        return tip
    if gh.compare(repo, tip, reviewed.commit)["merge_base_commit"]["sha"] != tip:

        def describe(dev_tip: str) -> Diagnostic:
            return Diagnostic(
                f"The pinned temporary source commit {field(reviewed.commit)} does not contain "
                f"the latest canonical branch tip {field(dev_tip)}.",
                f"Fetch {field(previous.url)} / {field(previous.branch)} and rebase the temporary "
                f"source branch {field(reviewed.branch)} onto its latest tip (observed "
                f"`{dev_tip}`). Push it, then use "
                "`scripts/vendor/manage.py` to update the consumer lock and vendored snapshot "
                "to the rebased SHA. The consumer lock's old pin alone is not a sufficient "
                "base; updating only the PR metadata or temporary branch without its lock pin "
                "will not fix this.",
            )

        problem = describe(tip)
        problem.notification_text = str(describe("LATEST_DEV_TIP"))
        raise problem
    return tip


def _record_from_message(message: str) -> dict:
    legacy = "----- BEGIN PRIMTS PROMOTION V1 -----"
    if legacy in message:
        message = message.replace(legacy, _BEGIN).replace(
            "----- END PRIMTS PROMOTION V1 -----", _END
        )
    begins = re.findall(r"----- BEGIN VENDOR PROMOTION V(\d+) -----", message)
    ends = re.findall(r"----- END VENDOR PROMOTION V(\d+) -----", message)
    if len(begins) != 1 or ends != begins:
        raise ValueError("Missing or ambiguous Vendor promotion metadata in commit message.")
    if begins[0] not in ("1", "2"):
        raise ValueError("Unsupported Vendor promotion metadata version.")
    version = int(begins[0])
    begin, end = _BEGIN.replace("V1", f"V{version}"), _END.replace("V1", f"V{version}")
    if message.index(end) < message.index(begin):
        raise ValueError("Promotion metadata end marker precedes its begin marker.")
    record = json.loads(message.split(begin, 1)[1].split(end, 1)[0])
    if (
        not isinstance(record, dict)
        or type(record.get("version")) is not int
        or record["version"] != version
    ):
        raise ValueError("Unsupported Vendor promotion metadata version.")
    if "trtllm_pr" in record:
        record["consumer_pr"] = record.pop("trtllm_pr")
        record["consumer_merge"] = record.pop("trtllm_merge")
        record["upstream_repository"] = "flashinfer-ai/flashinfer"
        record["consumer_base"] = "main"
        record["upstream_branch"] = "main"
    return record


def _record_text(record: dict) -> str:
    version = record["version"]
    begin, end = _BEGIN.replace("V1", f"V{version}"), _END.replace("V1", f"V{version}")
    return f"{begin}\n{json.dumps(record, indent=2, sort_keys=True)}\n{end}"


def _map_commits(
    commits: list[dict], prs: dict[int, dict], mappings: list[str], upstream_repo: str
) -> dict[str, int]:
    assignments: dict[str, int] = {}
    for mapping in mappings:
        prefix, separator, reference = mapping.partition("=")
        matches = [item["sha"] for item in commits if item["sha"].startswith(prefix)]
        if not separator or not re.fullmatch(r"[0-9a-f]{7,40}", prefix) or len(matches) != 1:
            raise ValueError(f"Ambiguous or invalid --map-upstream {mapping!r}.")
        number = _pr_number(reference, upstream_repo)
        if number not in prs or matches[0] in assignments:
            raise ValueError(f"Duplicate mapping or PR missing from --upstream-pr: {mapping!r}.")
        assignments[matches[0]] = number
    for item in commits:
        sha = item["sha"]
        if sha in assignments:
            continue
        if len(prs) == 1:
            assignments[sha] = next(iter(prs))
        elif sys.stdin.isatty():
            title = item["commit"]["message"].splitlines()[0]
            answer = input(f"Upstream PR for {sha[:12]} ({title}), choose {sorted(prs)}: ")
            number = _pr_number(answer, upstream_repo)
            if number not in prs:
                raise ValueError("Answer must identify a supplied upstream PR.")
            assignments[sha] = number
        else:
            raise ValueError(f"Provide --map-upstream {sha}=PR for every unmapped commit.")
    if set(assignments.values()) != set(prs):
        raise ValueError("Every supplied upstream PR must map to at least one new source commit.")
    return assignments


@dataclass
class Promotion:
    """An immutable source revision and the expected consumer/canonical states."""

    number: int
    main_sha: str
    previous: vendor.Vendor
    reviewed: vendor.Vendor
    canonical_repo: str
    fork: str
    record: dict
    consumer_repo: str = "NVIDIA/TensorRT-LLM"
    base_branch: str = "main"
    lock: str = _LOCK
    completed_pr: dict | None = None

    @property
    def branch(self) -> str:
        return f"chore/{self.previous.name}-promote-{self.number}-{self.reviewed.commit[:12]}"

    @property
    def title(self) -> str:
        return f"[None][chore] promote {self.previous.name} source from #{self.number}"

    @property
    def promoted(self) -> dict:
        result = self.reviewed.to_mapping()
        result.update(url=self.previous.url, branch=self.previous.branch)
        return result


def _check_current(gh: GitHub, plan: Promotion) -> dict | None:
    """Check the current consumer lock and return the live source ancestry proof."""
    current = _lock_at(gh, gh.consumer_repo, _main_sha(gh)).to_mapping()
    if current not in (plan.reviewed.to_mapping(), plan.promoted):
        raise ValueError(
            "Consumer branch's vendor lock has been superseded; do not promote this PR."
        )
    upstream_proof = _check_source(gh, plan.previous, plan.reviewed)
    if "checked_canonical_tip" in plan.record:
        _verify_upstream_snapshot(gh, plan.record)
    return upstream_proof


def _plan_identity(args: argparse.Namespace, gh: GitHub) -> Promotion:
    """Identify an operation from immutable consumer history, without live attribution."""
    number = _pr_number(args.source_pr, gh.consumer_repo)
    pr = gh.get(f"repos/{gh.consumer_repo}/pulls/{number}")
    if not pr.get("merged") or pr["base"]["ref"] != gh.base_branch:
        raise ValueError(
            "--source-pr must identify a PR already merged into the consumer base branch."
        )
    merge_sha = _sha(pr["merge_commit_sha"])
    merge = gh.get(f"repos/{gh.consumer_repo}/commits/{merge_sha}")
    previous = _lock_at(gh, gh.consumer_repo, merge["parents"][0]["sha"])
    reviewed = _lock_at(gh, gh.consumer_repo, merge_sha)
    canonical_repo = _repo_name(previous.url)
    source_repo = _repo_name(reviewed.url)
    expected_repo = _repo_name(f"https://github.com/{args.canonical_repo}")
    _run(["git", "check-ref-format", f"refs/heads/{args.canonical_branch}"])
    if canonical_repo.lower() != expected_repo.lower() or previous.branch != args.canonical_branch:
        raise ValueError(
            "Previous lock does not match the explicit canonical repository/branch; "
            "finish the preceding promotion first."
        )
    if (
        previous.commit == reviewed.commit
        or not reviewed.branch
        or (canonical_repo.lower() == source_repo.lower() and reviewed.branch == previous.branch)
    ):
        raise ValueError("The PR must introduce a new source SHA on a temporary branch.")
    fork = args.fork or _repo_name(_git(args.repo, "remote", "get-url", "fork"))
    record = {
        "version": 1,
        "kind": "promotion",
        "vendor": gh.vendor_name,
        "consumer_pr": f"https://github.com/{gh.consumer_repo}/pull/{number}",
        "consumer_merge": merge_sha,
        "consumer_base": gh.base_branch,
        "upstream_repository": gh.upstream_repo,
        "upstream_branch": gh.upstream_branch,
        "canonical_url": previous.url,
        "canonical_branch": previous.branch,
        "previous": previous.commit,
        "promoted": reviewed.commit,
        "source_url": reviewed.url,
        "source_branch": reviewed.branch,
    }
    if _is_upstream_main(gh, reviewed):
        record.update(version=2, source_mode="upstream-main")
    return Promotion(
        number,
        _main_sha(gh),
        previous,
        reviewed,
        canonical_repo,
        fork,
        record,
        consumer_repo=gh.consumer_repo,
        base_branch=gh.base_branch,
        lock=gh.lock,
    )


def _make_plan(
    args: argparse.Namespace,
    gh: GitHub,
    *,
    auto_match: bool = False,
    resolutions: dict[str, dict] | None = None,
) -> Promotion:
    plan = _plan_identity(args, gh)
    previous, reviewed, record = plan.previous, plan.reviewed, plan.record
    canonical_repo, fork = plan.canonical_repo, plan.fork
    # A completed operation is historical: later promotions, deleted temporary
    # forks, or changed upstream PR state must not make it run again or fail.
    existing = _find_followup(gh, plan, publish=args.publish)
    if existing and existing.get("merged"):
        _verify_followup(gh, plan, existing)
        plan.completed_pr = existing
        return plan
    _check_source_repo(gh, canonical_repo)
    upstream_proof = _check_source(gh, previous, reviewed)
    _check_fork(gh, fork, gh.consumer_repo)
    if upstream_proof is not None:
        if args.upstream_pr or args.unpaired_reason is not None or args.map_upstream:
            raise ValueError(
                "Upstream-main promotion uses ancestry proof, not per-commit attribution. "
                "Remove --upstream-pr, --unpaired-reason, and --map-upstream."
            )
        record.update(upstream_proof)
        record["attribution_scope"] = {"source": reviewed.source, "include": list(reviewed.include)}
        _check_current(gh, plan)
        return plan
    if getattr(args, "from_pr_description", False):
        if __package__:
            from . import metadata
        else:
            import metadata
        pr = gh.get(f"repos/{gh.consumer_repo}/pulls/{plan.number}")
        entry = metadata.parse(pr.get("body") or "", gh.vendor_name, gh.upstream_repo, lock=gh.lock)
        args.upstream_pr = [str(number) for number in entry["upstream_prs"]]
        args.unpaired_reason = entry["unpaired_reason"]
        resolutions = entry["resolutions"]
        auto_match = True
    if args.unpaired_reason is not None:
        if not args.unpaired_reason.strip() or args.upstream_pr or args.map_upstream:
            raise ValueError(
                "--unpaired-reason requires a nonempty reason and cannot be combined "
                "with --upstream-pr or --map-upstream."
            )
    elif not args.upstream_pr:
        raise ValueError(
            "Temporary-fork updates require --from-pr-description, --upstream-pr, "
            "or an explicit --unpaired-reason."
        )
    comparison = gh.compare(canonical_repo, previous.commit, reviewed.commit, all_commits=True)
    if comparison["merge_base_commit"]["sha"] != previous.commit:
        raise ValueError(
            "Reviewed source is not a fast-forward of the previous canonical revision."
        )
    commits = comparison["commits"]
    if not commits or any(len(item["parents"]) != 1 for item in commits):
        raise ValueError(
            "Promote requires a nonempty, linear source commit range; rebase merges first."
        )
    prs = {}
    for reference in args.upstream_pr:
        upstream_number = _pr_number(reference, gh.upstream_repo)
        if upstream_number in prs:
            raise ValueError("Duplicate --upstream-pr.")
        upstream = gh.get(f"repos/{gh.upstream_repo}/pulls/{upstream_number}")
        if upstream["base"]["ref"] != gh.upstream_branch or (
            upstream["state"] == "closed" and not upstream.get("merged")
        ):
            raise ValueError(
                f"Upstream PR must target {gh.upstream_branch} and be open (draft allowed) or merged."
            )
        prs[upstream_number] = upstream
    if auto_match and prs:
        if __package__:
            from . import metadata
        else:
            import metadata
        with tempfile.TemporaryDirectory(prefix="vendor-attribution-") as directory:
            entry = {
                "upstream_prs": list(prs),
                "unpaired_reason": None,
                "resolutions": resolutions or {},
            }
            assignments, evidence = metadata.resolve(gh, previous, reviewed, entry, Path(directory))
        record["attribution"] = evidence
        record["attribution_scope"] = {"source": reviewed.source, "include": list(reviewed.include)}
    else:
        assignments = _map_commits(commits, prs, args.map_upstream, gh.upstream_repo) if prs else {}
    upstream_main = _sha(
        gh.get(f"repos/{gh.upstream_repo}/git/ref/heads/{gh.upstream_branch}")["object"]["sha"]
    )
    upstream_base = gh.compare(canonical_repo, previous.commit, upstream_main)["merge_base_commit"][
        "sha"
    ]
    groups = []
    if args.unpaired_reason is not None:
        groups.append(
            {
                "commits": [item["sha"] for item in commits],
                "upstream_pr": None,
                "upstream_base": None,
                "upstream_head": None,
                "upstream_merge": None,
                "unpaired_reason": args.unpaired_reason.strip(),
                "refresh_policy": "retain",
            }
        )
    outside_scope = [
        item["sha"]
        for item in commits
        if item["sha"] in assignments and assignments[item["sha"]] is None
    ]
    if outside_scope:
        groups.append(
            {
                "commits": outside_scope,
                "upstream_pr": None,
                "upstream_base": None,
                "upstream_head": None,
                "upstream_merge": None,
                "unpaired_reason": (
                    "No changes to files selected by the vendor lock source/include. "
                    "No whole-commit upstream equivalence is claimed."
                ),
                "refresh_policy": "retain",
            }
        )
    for upstream_number, upstream in prs.items():
        groups.append(
            {
                "commits": [
                    item["sha"] for item in commits if assignments[item["sha"]] == upstream_number
                ],
                "upstream_pr": f"https://github.com/{gh.upstream_repo}/pull/{upstream_number}",
                "upstream_base": _sha(upstream["base"]["sha"]),
                "upstream_head": _sha(upstream["head"]["sha"]),
                "upstream_merge": upstream.get("merge_commit_sha")
                if upstream.get("merged")
                else None,
            }
        )
    record.update(
        {
            "upstream_base": _sha(upstream_base),
            "upstream_observed_main": upstream_main,
            "changes": groups,
        }
    )
    _check_current(gh, plan)
    return plan


def _check_followup_head(plan: Promotion, pr: dict) -> None:
    head = pr["head"]
    fork = (head.get("repo") or {}).get("full_name")
    if not isinstance(fork, str) or fork.lower() != plan.fork.lower() or head["ref"] != plan.branch:
        raise ValueError("Unexpected promotion PR fork or branch; inspect it before retrying.")


def _refresh_followup(gh: GitHub, plan: Promotion, match: dict) -> dict:
    pr = gh.get(f"repos/{gh.consumer_repo}/pulls/{match['number']}")
    _check_followup_head(plan, pr)
    if pr["number"] != match["number"] or pr["node_id"] != match["node_id"]:
        raise ValueError("Promotion PR identity changed during lookup.")
    return pr


def _find_followup(gh: GitHub, plan: Promotion, *, publish: bool = False) -> dict | None:
    """Find a unique follow-up or a completed promotion with only closed off-base history."""
    query = urlencode(
        {
            "state": "all",
            "head": f"{plan.fork.split('/')[0]}:{plan.branch}",
        }
    )
    prs = list(_pages(gh, f"repos/{gh.consumer_repo}/pulls?{query}"))
    if not prs:
        return None
    # GitHub's head filter specifies the owner, not the full fork name.
    for match in prs:
        _check_followup_head(plan, match)
    selected = prs[0]
    if len(prs) > 1:
        planned = [match for match in prs if match["base"]["ref"] == plan.base_branch]
        if (
            len(planned) != 1
            or not planned[0].get("merged_at")
            or any(match["state"] != "closed" for match in prs)
            or any(match["merged_at"] is not None for match in prs if match is not planned[0])
        ):
            # A shared branch cannot identify a promotion to resume. Only the
            # previously verified PR can be disarmed before stopping.
            verified = gh.verified_followups.get((plan.base_branch, plan.branch))
            known = [match for match in prs if match["node_id"] == verified]
            if not publish or not verified or len(known) != 1:
                raise ValueError("Ambiguous existing promotion PRs; inspect them before retrying.")
            pr = _refresh_followup(gh, plan, known[0])
            with _disarm_on_rejection(gh, plan, pr):
                raise ValueError(
                    f"Ambiguous existing promotion PRs including #{pr['number']}; "
                    "inspect them before retrying."
                )
        selected = planned[0]
    pr = _refresh_followup(gh, plan, selected)
    if len(prs) > 1 and not (
        pr.get("merged") and pr["state"] == "closed" and pr["base"]["ref"] == plan.base_branch
    ):
        raise ValueError("Ambiguous promotion history; cannot confirm the merged follow-up.")
    if pr["state"] == "closed" and not pr.get("merged"):
        raise ValueError("The promotion PR was closed without merging; inspect it before retrying.")
    with _disarm_on_rejection(gh, plan, pr if publish else None):
        if pr["base"]["ref"] != plan.base_branch:
            raise ValueError("Follow-up PR base changed; inspect the promotion before resuming.")
    return pr


def _local_branch(repo: Path, branch: str) -> str | None:
    reference = f"refs/heads/{branch}"
    for line in _git(
        repo, "for-each-ref", "--format=%(refname) %(objectname)", reference
    ).splitlines():
        name, sha = line.split()
        if name == reference:
            return _sha(sha)
    return None


def _recover_plan(args: argparse.Namespace, gh: GitHub, plan: Promotion) -> bool:
    """Restore verified provenance from Git/GitHub before consulting mutable metadata."""
    existing = _find_followup(gh, plan, publish=args.publish)
    if existing:
        with _disarm_on_rejection(gh, plan, existing if args.publish else None):
            _verify_followup(gh, plan, existing)
        if existing.get("merged"):
            plan.completed_pr = existing
            return True
    else:
        remote = gh.optional(f"repos/{plan.fork}/git/ref/heads/{plan.branch}")
        if remote:
            _verify_remote_commit(gh, plan, plan.fork, remote["object"]["sha"])
        else:
            sha = _local_branch(args.repo, plan.branch)
            if sha is None:
                return False
            _git(
                args.repo,
                "fetch",
                "--quiet",
                "--no-tags",
                f"https://github.com/{plan.consumer_repo}.git",
                plan.main_sha,
            )
            if _git(args.repo, "merge-base", sha, plan.main_sha) == sha:
                return False
            parents = _git(args.repo, "show", "-s", "--format=%P", sha).split()
            if len(parents) != 1 or _diff_paths(args.repo, parents[0], sha) != {plan.lock}:
                raise ValueError("Local promotion commit must change only the vendor lock.")
            _git(args.repo, "merge-base", "--is-ancestor", parents[0], plan.main_sha)
            _check_document_change(
                _local_lock_document(args.repo, plan.lock, parents[0]),
                _local_lock_document(args.repo, plan.lock, sha),
                plan,
            )
            message = _git(args.repo, "show", "-s", "--format=%B", sha)
            _adopt_record(plan, message)
            _verify_upstream_snapshot(gh, plan.record)
            if not re.search(r"^Signed-off-by: .+ <.+>$", message, re.MULTILINE):
                raise ValueError("Local promotion commit has no DCO sign-off.")
    with _disarm_on_rejection(gh, plan, existing if args.publish else None):
        _check_source_repo(gh, plan.canonical_repo)
        _check_fork(gh, plan.fork, gh.consumer_repo)
        _check_current(gh, plan)
    return True


def _adopt_record(plan: Promotion, message: str) -> None:
    """Keep the original upstream snapshot when resuming an already-published run."""
    existing = _record_from_message(message)
    stable_keys = set(plan.record) - {
        "upstream_base",
        "upstream_observed_main",
        "checked_canonical_tip",
        "changes",
    }
    if any(existing.get(key) != plan.record[key] for key in stable_keys):
        raise ValueError("Existing promotion metadata does not describe this source update.")
    _validate_snapshot(existing, plan.record["upstream_repository"])
    if "attribution_scope" in existing and existing["attribution_scope"] != {
        "source": plan.reviewed.source,
        "include": list(plan.reviewed.include),
    }:
        raise ValueError("Promotion attribution scope does not match the reviewed vendor lock.")
    if "changes" not in plan.record:
        # A verified operation identity can restore its entire durable snapshot.
        plan.record = existing
        return
    expected = {
        group["upstream_pr"]: (
            group["commits"],
            group.get("unpaired_reason"),
            group.get("refresh_policy"),
        )
        for group in plan.record["changes"]
    }
    actual = {
        group["upstream_pr"]: (
            group["commits"],
            group.get("unpaired_reason"),
            group.get("refresh_policy"),
        )
        for group in existing["changes"]
    }
    if actual != expected:
        raise ValueError("Existing promotion has different upstream PR/commit mappings.")
    plan.record = existing


def _validate_snapshot(record: dict, upstream_repo: str) -> None:
    _sha(record["upstream_base"])
    _sha(record["upstream_observed_main"])
    if "attribution_scope" in record:
        scope = record["attribution_scope"]
        if not isinstance(scope, dict) or set(scope) != {"source", "include"}:
            raise ValueError("Invalid promotion attribution scope.")
        vendor._validate_relative_path(scope["source"], "Attribution source")
        vendor._validate_include(scope["include"], record["vendor"])
    if record.get("version") == 2:
        if (
            record.get("source_mode") != "upstream-main"
            or _repo_name(record["source_url"]).lower() != upstream_repo.lower()
            or record["source_branch"] != record["upstream_branch"]
            or record["upstream_base"] != record["previous"]
            or "attribution_scope" not in record
            or "changes" in record
        ):
            raise ValueError("Invalid upstream-main promotion provenance.")
        _sha(record["checked_canonical_tip"])
        _sha(record["previous"])
        _sha(record["promoted"])
        return
    commits = []
    if not isinstance(record["changes"], list) or not record["changes"]:
        raise ValueError("Promotion metadata must contain source changes.")
    for group in record["changes"]:
        if not isinstance(group["commits"], list) or not group["commits"]:
            raise ValueError("Promotion change group has no commits.")
        commits.extend(_sha(sha) for sha in group["commits"])
        if group["upstream_pr"] is None:
            if (
                group.get("refresh_policy") != "retain"
                or not group.get("unpaired_reason", "").strip()
            ):
                raise ValueError(
                    "Unpaired promotion changes must retain an explicit reason/policy."
                )
        else:
            _pr_number(group["upstream_pr"], upstream_repo)
            _sha(group["upstream_base"])
            _sha(group["upstream_head"])
            if group["upstream_merge"] is not None:
                _sha(group["upstream_merge"])
    if len(set(commits)) != len(commits) or record["promoted"] not in commits:
        raise ValueError("Promotion metadata has duplicate or missing source commits.")


def _verify_upstream_snapshot(gh: GitHub, record: dict) -> None:
    """Verify recorded immutable ancestry, without consulting mutable branch tips."""
    if record.get("version") != 2:
        return
    chain = [
        record[key]
        for key in ("previous", "checked_canonical_tip", "promoted", "upstream_observed_main")
    ]
    for base, head in zip(chain, chain[1:]):
        if gh.compare(gh.upstream_repo, base, head)["merge_base_commit"]["sha"] != base:
            raise ValueError("Recorded upstream-main promotion ancestry is invalid.")


def _verified_lock_change(
    gh: GitHub, plan: Promotion, repo: str, sha: str, *, landed: bool = False
) -> str:
    commit = gh.get(f"repos/{repo}/commits/{_sha(sha)}")
    if len(commit["parents"]) != 1 or [item["filename"] for item in commit["files"]] != [gh.lock]:
        raise ValueError("Promotion commit must change only the vendor lock and have one parent.")
    parent = commit["parents"][0]["sha"]
    ancestor = sha if landed else parent
    comparison = gh.compare(gh.consumer_repo, ancestor, _main_sha(gh))
    if comparison["merge_base_commit"]["sha"] != ancestor:
        subject = "commit" if landed else "parent"
        raise ValueError(f"Promotion {subject} is not on the consumer base branch.")
    before = _lock_document_at(gh, repo, parent)
    after = _lock_document_at(gh, repo, sha)
    _check_document_change(before, after, plan)
    return commit["commit"]["message"]


def _verify_record(gh: GitHub, plan: Promotion, message: str) -> str:
    _adopt_record(plan, message)
    _verify_upstream_snapshot(gh, plan.record)
    if not re.search(r"^Signed-off-by: .+ <.+>$", message, re.MULTILINE):
        raise ValueError("Promotion commit has no DCO sign-off.")
    return message


def _verify_remote_commit(gh: GitHub, plan: Promotion, repo: str, sha: str) -> str:
    return _verify_record(gh, plan, _verified_lock_change(gh, plan, repo, sha))


def _verify_followup(gh: GitHub, plan: Promotion, pr: dict) -> str:
    if pr["base"]["ref"] != plan.base_branch:
        raise ValueError("Follow-up PR base changed; inspect the promotion before resuming.")
    if not pr.get("merged"):
        _check_followup_head(plan, pr)
        message = _verify_remote_commit(gh, plan, gh.consumer_repo, pr["head"]["sha"])
        gh.verified_followups[plan.base_branch, plan.branch] = pr["node_id"]
        return message
    landed = _sha(pr["merge_commit_sha"])
    message = _verified_lock_change(gh, plan, gh.consumer_repo, landed, landed=True)
    # GitHub chooses the squash message for a merge queue. Bind the signed-off
    # PR head to the landed commit using the queue's own completion event.
    query = {
        "query": (
            "query($id:ID!){node(id:$id){... on PullRequest{headRefOid mergeCommit{oid} "
            "timelineItems(last:1,itemTypes:[REMOVED_FROM_MERGE_QUEUE_EVENT]){nodes{"
            "... on RemovedFromMergeQueueEvent{reason beforeCommit{oid}}}}}}}"
        ),
        "variables": {"id": pr["node_id"]},
    }
    try:
        result = gh.api("graphql", method="POST", payload=query)
        node = result["data"]["node"]
        head_oid, merge_oid = node["headRefOid"], node["mergeCommit"]["oid"]
        events = node["timelineItems"]["nodes"]
        if result.get("errors") or not isinstance(events, list):
            raise ValueError("Incomplete GraphQL timeline response")
        removal = events[0] if events else None
        queued_merge = removal is not None and removal["reason"] == "merged"
        queue_oid = removal["beforeCommit"]["oid"] if queued_merge else None
    except (
        RuntimeError,
        OSError,
        subprocess.TimeoutExpired,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        raise RuntimeError(
            f"Cannot read queue history for {pr['html_url']}. Retry completion verification: {error}"
        ) from error
    head = _sha(pr["head"]["sha"])
    if head_oid != head or merge_oid != landed:
        raise ValueError("Follow-up head or landed commit changed during verification.")
    if queued_merge:
        if queue_oid != landed:
            raise ValueError("Landed SHA has no matching completed queue merge.")
        message = _verify_remote_commit(gh, plan, gh.consumer_repo, head)
    elif re.search(r"(?:BEGIN|END) (?:VENDOR|PRIMTS) PROMOTION", message):
        message = _verify_record(gh, plan, message)
    else:
        raise ValueError("Missing promotion provenance and no matching completed queue merge.")
    gh.verified_followups.pop((plan.base_branch, plan.branch), None)
    return message


def _check_document_change(before: dict, after: dict, plan: Promotion) -> None:
    if before["vendors"][plan.previous.name] != plan.reviewed.to_mapping():
        raise ValueError("Promotion parent does not contain the reviewed temporary pin.")
    expected = {**before, "vendors": {**before["vendors"], plan.previous.name: plan.promoted}}
    if expected != after:
        raise ValueError("Promotion commit is not the expected branch/URL-only lock change.")


@contextlib.contextmanager
def _source_repo(args: argparse.Namespace, plan: Promotion) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="vendor-promote-source-") as temporary:
        repo = args.source_repo or Path(temporary)
        if args.source_repo is None:
            print(f"Fetching reviewed vendor source {plan.reviewed.commit}...", flush=True)
            _git(repo, "init", "--quiet")
            _git(repo, "fetch", "--quiet", "--no-tags", plan.reviewed.url, plan.reviewed.commit)
        _git(repo, "cat-file", "-e", f"{plan.reviewed.commit}^{{commit}}")
        _git(repo, "merge-base", "--is-ancestor", plan.previous.commit, plan.reviewed.commit)
        yield repo


def _local_lock_document(worktree: Path, lock: str, revision: str | None = None) -> dict:
    content = (
        (worktree / lock).read_text()
        if revision is None
        else _git(worktree, "show", f"{revision}:{lock}")
    )
    return yaml.load(content, Loader=vendor._UniqueKeyLoader)


def _diff_paths(worktree: Path, *args: str) -> set[str]:
    # NUL-separated output keeps Git from quoting non-ASCII paths (core.quotePath).
    paths = _git(worktree, "diff", "--name-only", "--no-renames", "-z", *args, "--")
    return {path for path in paths.split("\0") if path}


def _pending_paths(worktree: Path) -> set[str]:
    # A file restored in the working tree can still have an unrelated staged edit.
    return _diff_paths(worktree, "HEAD") | _diff_paths(worktree, "--cached", "HEAD")


def _check_lock_only(worktree: Path, before: dict, plan: Promotion) -> None:
    _check_document_change(before, _local_lock_document(worktree, plan.lock), plan)
    if _pending_paths(worktree) != {plan.lock}:
        raise ValueError("Promotion must change only the vendor lock.")
    if _git(worktree, "ls-files", "--others", "--exclude-standard"):
        raise ValueError("Unexpected untracked files in the promotion worktree.")


def _prepare_commit(args: argparse.Namespace, plan: Promotion, source: Path) -> tuple[Path, str]:
    print(f"Fetching consumer base {plan.main_sha}...", flush=True)
    _git(
        args.repo,
        "fetch",
        "--quiet",
        "--no-tags",
        f"https://github.com/{plan.consumer_repo}.git",
        plan.main_sha,
    )
    worktree = args.worktree or args.repo.parent / plan.branch.removeprefix("chore/")
    worktree = worktree.resolve()
    branch_exists = _local_branch(args.repo, plan.branch) is not None
    missing_worktree = False
    if branch_exists and not worktree.exists():
        for block in _git(args.repo, "worktree", "list", "--porcelain", "-z").split("\0\0"):
            fields = dict(line.split(" ", 1) for line in block.split("\0") if " " in line)
            if fields.get("branch") != f"refs/heads/{plan.branch}":
                continue
            registered = Path(fields["worktree"])
            if registered.exists():
                worktree = registered
            else:
                missing_worktree = True
            break
    if worktree.exists():
        if _git(worktree, "branch", "--show-current") != plan.branch or _git(
            worktree, "rev-parse", "--path-format=absolute", "--git-common-dir"
        ) != _git(args.repo, "rev-parse", "--path-format=absolute", "--git-common-dir"):
            raise ValueError(
                f"Existing worktree is not this repository's promotion branch: {worktree}"
            )
        head = _git(worktree, "rev-parse", "HEAD")
        if _git(worktree, "merge-base", head, plan.main_sha) != head:
            if _git(worktree, "status", "--porcelain"):
                raise ValueError(
                    f"Completed promotion worktree contains unexpected edits: {worktree}"
                )
            _adopt_record(plan, _git(worktree, "log", "-1", "--format=%B"))
            parent = _git(worktree, "rev-parse", "HEAD^")
            _git(worktree, "merge-base", "--is-ancestor", parent, plan.main_sha)
            before = _local_lock_document(worktree, plan.lock, "HEAD^")
            _check_committed_lock(worktree, before, plan)
            lock = vendor._load_lock(worktree / plan.lock)
            vendor._verify_source(lock, lock.vendors[plan.previous.name], source)
            print(f"Reusing completed promotion commit {head} in {worktree}.", flush=True)
            return worktree, head
        print(f"Resuming incomplete promotion in {worktree}...", flush=True)
    else:
        print(f"Creating promotion worktree {worktree} (LFS downloads disabled)...", flush=True)
        if branch_exists:
            # Force is restricted to a registration whose directory is gone;
            # existing worktrees are reused and validated above, never replaced.
            flags = ("--force",) if missing_worktree else ()
            _git(args.repo, "worktree", "add", *flags, str(worktree), plan.branch)
            return _prepare_commit(args, plan, source)
        _git(args.repo, "worktree", "add", "-b", plan.branch, str(worktree), plan.main_sha)
    before = _local_lock_document(worktree, plan.lock, "HEAD")
    if before["vendors"][plan.previous.name] != plan.reviewed.to_mapping():
        raise ValueError("Worktree base no longer contains the reviewed temporary pin.")
    # Recover only the two states this tool writes. Preserve arbitrary user or
    # hook edits, including staged-only changes, instead of overwriting them.
    for revision in (None, ""):
        pending = _local_lock_document(worktree, plan.lock, revision)
        if pending != before:
            _check_document_change(before, pending, plan)
    if _pending_paths(worktree) - {plan.lock}:
        raise ValueError(
            "Incomplete promotion has changes outside the vendor lock; inspect before retrying."
        )
    if _git(worktree, "ls-files", "--others", "--exclude-standard"):
        raise ValueError("Incomplete promotion has untracked files; inspect before retrying.")
    lock = vendor._load_lock(worktree / plan.lock)
    print("Verifying source materialization and the lock-only change...", flush=True)
    vendor._verify_source(lock, lock.vendors[plan.previous.name], source)
    result = vendor.main(
        [
            "--lock",
            str(worktree / plan.lock),
            "pin",
            plan.previous.name,
            "--url",
            plan.previous.url,
            "--branch",
            plan.previous.branch,
            "--commit",
            plan.reviewed.commit,
            "--repo",
            str(source),
        ]
    )
    if result:
        raise ValueError("Vendor pin failed; worktree preserved for inspection.")
    _check_lock_only(worktree, before, plan)
    _git(worktree, "update-index", "--add", "--", plan.lock)
    print("Creating signed-off promotion commit...", flush=True)
    _git(worktree, "commit", "-s", "-F", "-", text=f"{plan.title}\n\n{_record_text(plan.record)}\n")
    if _git(worktree, "status", "--porcelain"):
        raise ValueError(f"Commit hooks left changes in {worktree}; inspect and retry.")
    _check_committed_lock(worktree, before, plan)
    return worktree, _git(worktree, "rev-parse", "HEAD")


def _check_committed_lock(worktree: Path, before: dict, plan: Promotion) -> None:
    _check_document_change(before, _local_lock_document(worktree, plan.lock), plan)
    if len(_git(worktree, "rev-list", "--parents", "-n", "1", "HEAD").split()) != 2:
        raise ValueError("Promotion commit must have exactly one parent.")
    if _diff_paths(worktree, "HEAD^", "HEAD") != {plan.lock}:
        raise ValueError("Commit hooks added changes outside the vendor lock.")
    message = _git(worktree, "log", "-1", "--format=%B")
    if _record_from_message(message) != plan.record:
        raise ValueError("Commit hooks changed the promotion provenance.")
    if not re.search(r"^Signed-off-by: .+ <.+>$", message, re.MULTILINE):
        raise ValueError("Promotion commit has no DCO sign-off.")


def _check_auto_merge(gh: GitHub) -> bool:
    """Check publication settings and return whether the base requires a squash queue."""
    settings = gh.get(f"repos/{gh.consumer_repo}")
    if not settings.get("allow_auto_merge") or not settings.get("allow_squash_merge"):
        raise ValueError("Repository must allow auto-merge and squash merging.")
    rules = gh.api(f"repos/{gh.consumer_repo}/rules/branches/{gh.base_branch}")
    if not isinstance(rules, list):
        raise ValueError("Expected a list of consumer branch rules.")
    queues = [rule for rule in rules if rule["type"] == "merge_queue"]
    if any((rule.get("parameters") or {}).get("merge_method") != "SQUASH" for rule in queues):
        raise ValueError("Promotion requires a SQUASH merge queue.")
    return bool(queues)


def _disable_auto_merge(gh: GitHub, pr: dict) -> None:
    gh.api(
        "graphql",
        method="POST",
        payload={
            "query": (
                "mutation($id:ID!){disablePullRequestAutoMerge("
                "input:{pullRequestId:$id}){clientMutationId}}"
            ),
            "variables": {"id": pr["node_id"]},
        },
    )


def _report_merged(pr: dict) -> None:
    print(
        f"Promotion merged: {pr['html_url']}\n"
        f"Squash commit: {pr['merge_commit_sha']}\n"
        "Final lock-only change, provenance, and DCO sign-off verified.",
        flush=True,
    )


def _merge_status(gh: GitHub, pr: dict) -> dict:
    status_query = {
        "query": (
            "query($id:ID!){node(id:$id){... on PullRequest{headRefOid baseRefName mergeStateStatus "
            "isMergeQueueEnabled isInMergeQueue autoMergeRequest{enabledAt} merged closed}}}"
        ),
        "variables": {"id": pr["node_id"]},
    }
    response = gh.api("graphql", method="POST", payload=status_query)
    node = response["data"]["node"]
    if response.get("errors") or not isinstance(node, dict):
        raise RuntimeError("GitHub returned incomplete follow-up merge status.")
    return node


def _disarm_followup(gh: GitHub, pr: dict) -> None:
    """Reconcile both admission states, including a pending request entering the queue."""
    node = _merge_status(gh, pr)
    last_error = None
    for _ in range(3):
        if (
            node["merged"]
            or node["closed"]
            or not (node["isInMergeQueue"] or node["autoMergeRequest"])
        ):
            break
        try:
            if node["isInMergeQueue"]:
                gh.api(
                    "graphql",
                    method="POST",
                    payload={
                        "query": "mutation($id:ID!){dequeuePullRequest(input:{id:$id}){clientMutationId}}",
                        "variables": {"id": pr["node_id"]},
                    },
                )
            else:
                _disable_auto_merge(gh, pr)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            # GitHub may have applied the mutation or advanced the request before replying.
            last_error = error
        node = _merge_status(gh, pr)
    if node["merged"]:
        raise RuntimeError("Follow-up already merged; verify the landed promotion.")
    if node["isInMergeQueue"] or node["autoMergeRequest"]:
        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(f"GitHub still reports an active merge request{detail}")


def _admission_state(gh: GitHub, pr: dict) -> str:
    """Report GitHub state without changing an unverified PR."""
    try:
        node = _merge_status(gh, pr)
        if node["isInMergeQueue"]:
            return "in merge queue"
        if node["autoMergeRequest"]:
            return "auto-merge pending"
        if node["merged"] or node["closed"]:
            return "merged" if node["merged"] else "closed"
        return "no pending merge request"
    except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        return "merge and queue state unknown"


@contextlib.contextmanager
def _disarm_on_rejection(gh: GitHub, plan: Promotion, pr: dict | None) -> Iterator[None]:
    """Preserve the verification failure and surface any unconfirmed cancellation."""
    try:
        yield
    except (ValueError, KeyError, TypeError) as rejection:
        if pr is not None and pr["state"] == "open":
            verified = gh.verified_followups.get((plan.base_branch, plan.branch))
            if not verified or pr["node_id"] != verified:
                raise ValueError(
                    f"{rejection} PR #{pr['number']}: {_admission_state(gh, pr)}. "
                    "No verified promotion identity; inspect and cancel manually if necessary."
                ) from rejection
            try:
                _disarm_followup(gh, pr)
            except (
                RuntimeError,
                OSError,
                subprocess.TimeoutExpired,
                ValueError,
                KeyError,
                TypeError,
            ) as error:
                raise RuntimeError(
                    f"{rejection}. Cannot confirm cancellation for {pr['html_url']}: {error}"
                ) from error
        raise


def _checked_merge_status(gh: GitHub, plan: Promotion, pr: dict) -> dict:
    node = _merge_status(gh, pr)
    if node["headRefOid"] != pr["head"]["sha"]:
        raise ValueError("Follow-up PR head changed; revalidate before enabling auto-merge.")
    if node["baseRefName"] != plan.base_branch:
        raise ValueError("Follow-up PR base changed; revalidate before enabling auto-merge.")
    return node


def _arm_auto_merge(gh: GitHub, plan: Promotion, pr: dict, message: str) -> None:
    with _disarm_on_rejection(gh, plan, pr):
        _request_auto_merge(gh, plan, pr, message)


def _request_auto_merge(gh: GitHub, plan: Promotion, pr: dict, message: str) -> None:
    queued_base = _check_auto_merge(gh)
    _check_current(gh, plan)
    number, head = pr["number"], pr["head"]["sha"]
    node = _checked_merge_status(gh, plan, pr)
    if node["merged"]:
        _verify_followup(gh, plan, gh.get(f"repos/{gh.consumer_repo}/pulls/{number}"))
        return
    if queued_base != node["isMergeQueueEnabled"]:
        raise ValueError("Merge queue policy changed; revalidate before enabling auto-merge.")
    if queued_base:
        if node["isInMergeQueue"] or node["autoMergeRequest"]:
            return
        gh.api(
            "graphql",
            method="POST",
            payload={
                "query": (
                    "mutation($input:EnablePullRequestAutoMergeInput!){"
                    "enablePullRequestAutoMerge(input:$input){clientMutationId}}"
                ),
                "variables": {"input": {"pullRequestId": pr["node_id"], "expectedHeadOid": head}},
            },
        )
        latest = _checked_merge_status(gh, plan, pr)
        if latest["merged"]:
            _verify_followup(gh, plan, gh.get(f"repos/{gh.consumer_repo}/pulls/{number}"))
        elif not (latest["isInMergeQueue"] or latest["autoMergeRequest"]):
            raise ValueError("GitHub did not confirm queue entry or pending auto-merge.")
        print(f"Requested squash merge via the merge queue: {pr['html_url']}", flush=True)
        return
    title, _, body = message.partition("\n")
    saved = pr.get("auto_merge")
    if saved:
        if (
            saved.get("merge_method") == "squash"
            and saved.get("commit_title") == title
            and saved.get("commit_message", "").strip() == body.strip()
        ):
            print(f"Existing squash auto-merge message verified: {pr['html_url']}")
            return
        raise ValueError("Existing auto-merge message differs. Inspect before retrying.")
    # Query only necessary fields: gh pr merge's broader PR query can require
    # read:org even when the token already has permission to merge this PR.
    operation = (
        "mergePullRequest" if node["mergeStateStatus"] == "CLEAN" else "enablePullRequestAutoMerge"
    )
    input_type = (
        "MergePullRequestInput"
        if operation == "mergePullRequest"
        else "EnablePullRequestAutoMergeInput"
    )
    gh.api(
        "graphql",
        method="POST",
        payload={
            "query": f"mutation($input:{input_type}!){{{operation}(input:$input){{clientMutationId}}}}",
            "variables": {
                "input": {
                    "pullRequestId": pr["node_id"],
                    "expectedHeadOid": head,
                    "mergeMethod": "SQUASH",
                    "commitHeadline": title,
                    "commitBody": body.strip(),
                }
            },
        },
    )
    updated = gh.get(f"repos/{gh.consumer_repo}/pulls/{number}")
    if updated.get("merged"):
        _verify_followup(gh, plan, updated)
        _report_merged(updated)
    else:
        saved = updated.get("auto_merge") or {}
        if (
            updated["head"]["sha"] != head
            or updated["base"]["ref"] != plan.base_branch
            or saved.get("merge_method") != "squash"
            or saved.get("commit_title") != title
            or saved.get("commit_message", "").strip() != body.strip()
        ):
            raise ValueError("Auto-merge message/head/base verification failed.")
        print(f"Squash auto-merge enabled and message verified: {updated['html_url']}")


def _pr_body(plan: Promotion, message: str) -> str:
    unpaired = ""
    if plan.record.get("source_mode") == "upstream-main":
        unpaired = (
            "This source pin is reachable from the configured upstream branch and contains "
            "the checked canonical dev tip. Version 2 provenance records that immutable "
            "ancestry instead of upstream PR mappings. A future refresh must verify that "
            "its chosen upstream target contains this pin before omitting its commits.\n\n"
        )
    elif any(group["upstream_pr"] is None for group in plan.record["changes"]):
        unpaired = (
            "Some source commits have no paired upstream PR. Their provenance "
            "records an explicit reason and `refresh_policy: retain`, including commits "
            "outside the lock-selected scope when applicable. A future refresh must "
            "retain these commits until an upstream pairing or equivalence "
            "is explicitly established.\n\n"
        )
    return (
        "@coderabbitai summary\n\n## Description\n\n"
        f"Promote the exact source revision reviewed in {plan.record['consumer_pr']}.\n"
        f"Only `vendors.{plan.previous.name}` in `{plan.lock}` changes its URL/branch. "
        "The source SHA, selected vendor files, compatibility patch, and digests are "
        "unchanged.\n\n"
        f"{unpaired}"
        "## Test Coverage\n\nSource materialization and lock-only diff verified by the promotion tool. "
        "No new kernel behavior. The tool posts "
        f"`{_CI_SKIP_COMMAND}` to request the bot's no-code-change CI path. "
        "Automatic GitHub checks and required reviews still apply.\n\n"
        "## PR Checklist\n\n"
        "- [x] No runtime/API/dependency changes.\n"
        "- [x] Immutable source pin and vendor content preserved.\n"
        "- [x] Please check this after reviewing the above items as appropriate for this PR.\n\n"
        "## Promotion commit message\n\n"
        "The signed-off follow-up head records the following provenance. Preserve it in "
        "the squash message for direct merges. GitHub controls the squash message for queued "
        "merges; the tool verifies the landed lock change and the merged PR's head.\n\n"
        f"```text\n{message.strip()}\n```\n"
    )


def _checked_ci_followup(gh: GitHub, plan: Promotion, pr: dict) -> dict:
    """Read the current follow-up and reject changes before requesting CI skip."""
    current = gh.get(f"repos/{gh.consumer_repo}/pulls/{pr['number']}")
    if current.get("merged"):
        _verify_followup(gh, plan, current)
        _report_merged(current)
        return current
    if (
        current["state"] != "open"
        or current["head"]["sha"] != pr["head"]["sha"]
        or current["base"]["ref"] != plan.base_branch
    ):
        raise ValueError("Follow-up PR closed or changed before the CI request; inspect it.")
    return current


def _ensure_ci_skip(gh: GitHub, plan: Promotion, pr: dict) -> dict:
    """Request the no-code-change bot path once across sequential retries."""
    current = _checked_ci_followup(gh, plan, pr)
    if current.get("merged"):
        return current
    _check_current(gh, plan)
    _verify_followup(gh, plan, current)
    actor = gh.get("user")["login"]
    endpoint = f"repos/{gh.consumer_repo}/issues/{pr['number']}/comments"
    page = 1
    while True:
        comments = gh.api(f"{endpoint}?per_page=100&page={page}")
        if not isinstance(comments, list):
            raise ValueError("Unexpected issue-comment response; refusing a duplicate CI request.")
        requested = any(
            comment.get("body", "").strip() == _CI_SKIP_COMMAND
            and comment.get("user", {}).get("login") == actor
            for comment in comments
        )
        if requested or len(comments) < 100:
            break
        page += 1
    current = _checked_ci_followup(gh, plan, pr)
    if current.get("merged"):
        return current
    if requested:
        print(f"Existing CI skip request found: {current['html_url']}", flush=True)
        return current
    comment = gh.api(endpoint, method="POST", payload={"body": _CI_SKIP_COMMAND})
    print(f"Posted CI skip request: {comment['html_url']}", flush=True)
    return current


def _prepare_followup(
    args: argparse.Namespace, gh: GitHub, plan: Promotion, existing: dict | None
) -> tuple[dict, str]:
    remote = gh.optional(f"repos/{plan.fork}/git/ref/heads/{plan.branch}")
    if existing:
        message = _verify_followup(gh, plan, existing)
        if existing.get("merged"):
            return existing, message
        sha = existing["head"]["sha"]
        if remote is None or remote["object"]["sha"] != sha:
            raise ValueError("Follow-up branch is missing or changed; inspect before resuming.")
    elif remote:
        sha = remote["object"]["sha"]
        message = _verify_remote_commit(gh, plan, plan.fork, sha)
    else:
        message = ""
    if args.auto_merge:
        _check_auto_merge(gh)
    _check_current(gh, plan)
    with _source_repo(args, plan) as source:
        if remote is None:
            worktree, sha = _prepare_commit(args, plan, source)
            message = _git(worktree, "log", "-1", "--format=%B")
        _check_current(gh, plan)
        # Persist provenance remotely before changing the canonical source branch.
        if remote is None:
            print(f"Publishing follow-up branch {plan.fork}:{plan.branch}...", flush=True)
            _git(
                worktree,
                "push",
                f"https://github.com/{plan.fork}.git",
                f"{sha}:refs/heads/{plan.branch}",
            )
        _check_current(gh, plan)
        # No force push: Git also enforces the fast-forward constraint remotely.
        print(f"Ensuring canonical branch points to {plan.reviewed.commit}...", flush=True)
        _git(
            source,
            "push",
            plan.previous.url,
            f"{plan.reviewed.commit}:refs/heads/{plan.previous.branch}",
        )
        print(f"Canonical branch now contains reviewed revision {plan.reviewed.commit}.")
    _check_current(gh, plan)
    if existing is None:
        print("Creating the lock-only follow-up PR...", flush=True)
        existing = gh.api(
            f"repos/{gh.consumer_repo}/pulls",
            method="POST",
            payload={
                "title": plan.title,
                "body": _pr_body(plan, message),
                "base": plan.base_branch,
                "head": f"{plan.fork.split('/')[0]}:{plan.branch}",
                "head_repo": plan.fork.split("/")[1],
            },
        )
    return existing, message


def _publish(
    args: argparse.Namespace,
    gh: GitHub,
    plan: Promotion,
    *,
    on_created: Callable[[int], None] | None = None,
) -> dict:
    """Create or resume a lock-only promotion.

    Call on_created with the new follow-up PR number before requesting CI skip.
    Never call it when reusing an existing PR.
    """
    if plan.completed_pr is not None:
        _report_merged(plan.completed_pr)
        return plan.completed_pr
    existing = _find_followup(gh, plan, publish=args.publish)
    creating = existing is None
    with _disarm_on_rejection(gh, plan, existing):
        existing, message = _prepare_followup(args, gh, plan, existing)
    if existing.get("merged"):
        _report_merged(existing)
        return existing
    print(f"Lock-only promotion PR: {existing['html_url']}")
    if creating and on_created is not None:
        on_created(existing["number"])
    with _disarm_on_rejection(gh, plan, existing):
        existing = _ensure_ci_skip(gh, plan, existing)
    if existing.get("merged"):
        return existing
    if args.auto_merge:
        _arm_auto_merge(gh, plan, existing, message)
    if args.wait:
        deadline = time.monotonic() + args.timeout
        while True:
            current = gh.get(f"repos/{gh.consumer_repo}/pulls/{existing['number']}")
            if current.get("merged"):
                _verify_followup(gh, plan, current)
                _report_merged(current)
                break
            with _disarm_on_rejection(gh, plan, current):
                if (
                    current["state"] == "closed"
                    or current["head"]["sha"] != existing["head"]["sha"]
                    or current["base"]["ref"] != plan.base_branch
                ):
                    raise ValueError(
                        "Follow-up PR closed or changed while waiting; inspect before proceeding."
                    )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Promotion PR is still pending; rerun promote to verify after merge."
                )
            time.sleep(min(15, max(0, deadline - time.monotonic())))
    return existing


def main(argv: list[str] | None = None) -> int:
    """Run the maintainer CLI; dry-run unless publication is explicitly requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    promote = commands.add_parser(
        "promote",
        help="Promote a merged consumer source update.",
        epilog="Attribution options are required for temporary-fork updates, but not for a "
        "pin on the configured upstream branch that contains the live canonical dev tip.",
    )
    promote.add_argument("--source-pr", required=True)
    promote.add_argument("--vendor", required=True, help="Vendor key in the lock file.")
    promote.add_argument(
        "--lock",
        default=_LOCK,
        help="Vendor lock that defines --vendor, relative to the consumer repository root "
        f"(default: {_LOCK}).",
    )
    promote.add_argument("--consumer-repo", default="NVIDIA/TensorRT-LLM")
    promote.add_argument("--base-branch", default="main")
    promote.add_argument("--upstream-repo", required=True, help="Upstream OWNER/REPO.")
    promote.add_argument("--upstream-branch", default="main")
    promote.add_argument(
        "--canonical-repo",
        required=True,
        help="Explicit canonical source fork OWNER/REPO (not the developer's temporary fork).",
    )
    promote.add_argument(
        "--canonical-branch",
        required=True,
        help="Expected canonical branch; specify a dated branch when applicable.",
    )
    provenance = promote.add_mutually_exclusive_group()
    provenance.add_argument("--upstream-pr", action="append", default=[])
    provenance.add_argument(
        "--from-pr-description",
        action="store_true",
        help="Read contributor metadata and automatically match upstream commits.",
    )
    provenance.add_argument(
        "--unpaired-reason",
        help="Explicit exception for changes with no upstream PR; retain them during refresh.",
    )
    promote.add_argument("--map-upstream", action="append", default=[], metavar="COMMIT=PR")
    promote.add_argument(
        "--auto-match",
        action="store_true",
        help="Match --upstream-pr commits automatically instead of prompting.",
    )
    promote.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    promote.add_argument(
        "--fork", help="Consumer publishing fork OWNER/REPO; defaults to remote 'fork'."
    )
    promote.add_argument(
        "--source-repo",
        type=Path,
        help="Local source repository containing both immutable SHAs.",
    )
    promote.add_argument("--worktree", type=Path, help="New/preserved follow-up worktree path.")
    promote.add_argument(
        "--publish",
        action="store_true",
        help="Publish the lock-only PR and post the no-code-change /bot skip request.",
    )
    promote.add_argument("--auto-merge", action="store_true")
    promote.add_argument(
        "--wait", action="store_true", help="Wait for merge and verify final commit metadata."
    )
    promote.add_argument(
        "--timeout", type=int, default=3600, help="Maximum --wait duration in seconds."
    )
    args = parser.parse_args(argv)
    if (args.auto_merge or args.wait) and not args.publish:
        parser.error("--auto-merge and --wait require --publish")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        args.lock = vendor._lock_location(args.lock, "--lock")
    except vendor.VendorError as error:
        parser.error(str(error))
    args.repo = args.repo.resolve()
    try:
        if not vendor._NAME_PATTERN.fullmatch(args.vendor):
            raise ValueError("Invalid vendor key.")
        _repo_name(f"https://github.com/{args.upstream_repo}")
        gh = GitHub(
            args.consumer_repo,
            args.vendor,
            args.upstream_repo,
            args.base_branch,
            args.upstream_branch,
            lock=args.lock,
        )
        if args.map_upstream and (args.auto_match or args.from_pr_description):
            raise ValueError("Explicit --map-upstream cannot accompany automatic matching.")
        plan = _make_plan(
            args,
            gh,
            auto_match=args.auto_match or args.from_pr_description,
        )
        mode = (
            "ALREADY COMPLETED" if plan.completed_pr else "PUBLISH" if args.publish else "DRY RUN"
        )
        print(f"{mode}: {plan.canonical_repo}:{plan.previous.branch}", flush=True)
        print(f"Source: {plan.previous.commit} -> {plan.reviewed.commit}")
        print(f"Follow-up: {plan.fork}:{plan.branch}")
        print(_record_text(plan.record))
        if args.publish:
            _publish(args, gh, plan)
        elif plan.completed_pr is not None:
            _report_merged(plan.completed_pr)
        else:
            print(f"On publication: post {_CI_SKIP_COMMAND}")
            print(f"Squash auto-merge: {'enabled' if args.auto_merge else 'off'}")
            print("No remote writes or consumer worktree changes. Use --publish to proceed.")
        return 0
    except (
        RuntimeError,
        ValueError,
        OSError,
        KeyError,
        subprocess.TimeoutExpired,
        vendor.VendorError,
    ) as error:
        print(f"Promotion stopped: {error}", file=sys.stderr)
        print(
            "Any completed pushes/PRs are preserved. Inspect the error before retrying.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
