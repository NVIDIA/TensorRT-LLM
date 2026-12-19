# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TestsDefRule — narrows CI when files under tests/ change.

Handles any path under `tests/` whose first component (after the
`tests/integration/defs/` strip) appears in some YAML entry's namespace.
For `test_*.py` files, AST scope mapping yields function-level anchors
(`file::TestC::test_m`) when every changed line lands in a pytest scope;
otherwise file-level. L0 tests that import a changed test module are also
selected. For Python helpers, direct static imports identify
their test-file consumers. Ambiguous helpers and other non-test paths
(conftest and data files) walk up enclosing directories to the narrowest
YAML-covered ancestor.

Paths matched by `out_of_scope_rule.is_out_of_scope` (QA / dev test
lists, `.test_durations`, and microbenchmarks) are excluded from candidates
so `OutOfScopeRule`'s noop claim is not overridden by a testdef contribution.
Documentation paths are likewise left to `DocsRule`.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path, PurePosixPath
from typing import Optional

from cbts.blocks import Stage, YAMLIndex
from cbts.repository_reference import RepositoryReferenceIndex

from ._helpers import (
    iter_diff_added_post_line_numbers,
    iter_diff_post_line_numbers,
    iter_diff_pre_image,
    lookup_paths_into_block_filters,
    reconstruct_diff_pre_image,
    resolve_affected_stages,
    stages_by_yaml_stem,
)
from .base import PRInputs, Rule, RuleResult
from .docs import is_docs_path
from .out_of_scope import is_out_of_scope
from .perf_model_paths import MODEL_PATHS, model_path_filters

# Changes touching at least this fraction of all blocks (top-level conftest,
# common.py, …) are too broad to narrow usefully and trigger fallback.
BLAST_RADIUS_FRACTION = 0.8

ACCURACY_REFS_PREFIX = "tests/integration/defs/accuracy/references/"
ACCURACY_DIR = "tests/integration/defs/accuracy"
DEFS_GIT_PREFIX = "tests/integration/defs/"
QA_PERF_HARNESS_SOURCES = {
    f"{DEFS_GIT_PREFIX}perf/test_perf.py",
    f"{DEFS_GIT_PREFIX}perf/utils.py",
}
QA_PERF_FUNCTIONAL_TEST = "unittest/others/test_perf_qa_functional.py"

# List a shared MoE helper only if each consumer is a test module with a direct, static import.
_MOE_SHARED_TEST_HELPERS = {
    "tests/unittest/_torch/moe/megamoe_ugpu_test_utils.py",
    "tests/unittest/_torch/moe/megamoe_staging_test_utils.py",
    "tests/unittest/_torch/moe/megamoe_live_rows_test_utils.py",
}

M3_UNIT_DIR = "unittest/_torch/modeling_v2/models/minimax_m3"
_M3_SM107_TARGETS = {tp: f"{M3_UNIT_DIR}/minimax_m3_nvfp4__sm_107__tp{tp}" for tp in (2, 4, 8)}
_M3_SM107_ROUTER_TESTS = {
    tp: f"{M3_UNIT_DIR}/minimax_m3_nvfp4__sm_107__tp{tp}/ops/moe/test_modeling_v2_m3_router_tc.py"
    for tp in (2, 4, 8)
}
_M3_SM107_MOE_TEST_GROUPS = {
    tp: tuple(f"{_M3_SM107_TARGETS[tp]}/{relative}" for relative in relative_paths)
    + (_M3_SM107_ROUTER_TESTS[tp],)
    for tp, relative_paths in {
        2: (
            "ops/moe/test_modeling_v2_m3_moe_engine.py",
            "ops/moe/test_modeling_v2_m3_moe_epoch_wrap.py",
            "ops/m3_moe/test_modeling_v2_m3_moe_flat_gate.py",
            "ops/m3_moe/test_modeling_v2_m3_moe_sh_take.py",
            "ops/moe/test_modeling_v2_m3_moe_triton_finalize.py",
            "ops/moe/test_modeling_v2_m3_fp32_router_rows.py",
            "ops/moe/test_modeling_v2_m3_moe_finalize_rows.py",
        ),
        4: (
            "ops/moe/test_modeling_v2_m3_moe16_engine.py",
            "ops/moe/test_modeling_v2_m3_moe_engine.py",
            "ops/m3_moe/test_modeling_v2_m3_moe_flat_gate_tp4.py",
        ),
        8: ("ops/moe/test_modeling_v2_m3_moe_engine.py",),
    }.items()
}
_K3_TP16_EP1_UNIT_DIR = (
    "unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1"
)
_GLM_SM107_UNIT_DIR = (
    "unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency"
)

# These additive associations cover component tests in both category/ and
# ops/category/. Function/class-scoped changes keep their precise AST anchors.
MODELING_V2_TEST_GROUPS: dict[str, tuple[str, ...]] = {
    "tests/unittest/_torch/moe/megamoe_staging_test_utils.py": (
        "unittest/_torch/modeling_v2/models/glm_moe_dsa/"
        "glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/test_modeling_v2_megamoe_staging.py",
    ),
    "tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py": (
        "unittest/_torch/modeling_v2",
    ),
    "tests/unittest/_torch/visual_gen/multi_gpu/_worker_pool.py": (
        "unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/"
        "test_distributed_transformer_and_vae.py",
        "unittest/_torch/visual_gen/test_wino_vae_kernels.py",
    ),
    f"tests/{_K3_TP16_EP1_UNIT_DIR}/ops/moe/_k3_moe_engines.py": (_K3_TP16_EP1_UNIT_DIR,),
    # This GPU-only anchor selects spec without its separately registered CPU siblings.
    f"tests/{_GLM_SM107_UNIT_DIR}/test_modeling_v2_mtp_draft_moe.py": (
        f"{_GLM_SM107_UNIT_DIR}/spec/test_modeling_v2_draft_token_table.py",
    ),
    **{
        f"tests/{_GLM_SM107_UNIT_DIR}/spec/{name}": (
            f"{_GLM_SM107_UNIT_DIR}/test_modeling_v2_mtp_draft_moe.py",
        )
        for name in ("_draft_step_op_matrix.py", "_draft_step_rank_job.py")
    },
    **{
        f"tests/{_GLM_SM107_UNIT_DIR}/{relative}": (
            f"{_GLM_SM107_UNIT_DIR}/gemm",
            f"{_GLM_SM107_UNIT_DIR}/ops/gemm/test_modeling_v2_router_gemm.py",
        )
        for relative in (
            "ops/gemm/test_modeling_v2_router_gemm.py",
            "gemm/test_modeling_v2_dense_mlp_small_m.py",
            "gemm/test_modeling_v2_draft_hidden_half.py",
            "gemm/test_modeling_v2_fused_a_gemm.py",
            "gemm/test_modeling_v2_indexer_q_tail.py",
            "gemm/test_modeling_v2_low_m_gemm.py",
            "gemm/test_modeling_v2_o_proj_publish.py",
            "gemm/test_modeling_v2_q_b_fp8_rope.py",
        )
    },
    **{
        f"tests/{M3_UNIT_DIR}/minimax_m3_nvfp4__sm_103__tp{tp}/{relative}": (
            f"{M3_UNIT_DIR}/minimax_m3_nvfp4__sm_103__tp{tp}/comm",
            f"{M3_UNIT_DIR}/minimax_m3_nvfp4__sm_103__tp{tp}/ops/comm",
        )
        for tp in (4, 8)
        for relative in (
            "comm/_rank_job.py",
            "comm/_m3_allreduce_op_matrix.py",
            "comm/test_modeling_v2_m3_allreduce.py",
            "ops/comm/_m3_mc_allreduce_norm_op_matrix.py",
            "ops/comm/test_modeling_v2_m3_mc_allreduce_norm_op_matrix.py",
            "ops/comm/test_modeling_v2_m3_mc_finalize_allreduce_norm.py",
        )
    },
    **{
        f"tests/{target}/{relative}": (target,)
        for tp, target in _M3_SM107_TARGETS.items()
        for relative in (
            "comm/_rank_job.py",
            "comm/_m3_allreduce_op_matrix.py",
            "ops/comm/_m3_mc_allreduce_norm_op_matrix.py",
            *(("ops/comm/_m3_moe_push_op_matrix.py",) if tp == 2 else ()),
            *(("ops/moe/_m3_moe_push_op_matrix.py",) if tp == 8 else ()),
            *(
                (
                    "comm/_m3_capture_in_boundary_op_matrix.py",
                    "comm/_m3_draft_ar_norm_op_matrix.py",
                )
                if tp == 4
                else ()
            ),
            *(("comm/_sampled_accept_tp8.py",) if tp == 8 else ()),
        )
    },
    **{
        f"tests/{path}": group
        for tp, group in _M3_SM107_MOE_TEST_GROUPS.items()
        for path in (
            *group,
            f"{_M3_SM107_TARGETS[tp]}/ops/moe/_m3_moe_operands.py",
            f"{M3_UNIT_DIR}/minimax_m3_nvfp4__sm_107__tp{tp}/ops/moe/_m3_router.py",
        )
    },
}

_CLASS_RE = re.compile(r"class\s+(\w+)")
# `acceptance_length.yaml` keys tests directly (`TestC::test_m`) instead of
# by HF model name, unlike every other reference YAML.
_TEST_ID_KEY_RE = re.compile(r"^(Test\w+)::(\w+)$")


def _has_directory_entry(prefix_to_entries: dict[str, set[str]]) -> bool:
    paths = (
        entry.split(maxsplit=1)[0] for entries in prefix_to_entries.values() for entry in entries
    )
    return any("::" not in path and not path.endswith(".py") for path in paths)


def _direct_test_importers(
    repo_root: Path,
    git_path: str,
    reference_index: RepositoryReferenceIndex | None = None,
) -> list[str] | None:
    """Return direct static test importers or None for directory fallback."""
    if not git_path.startswith(DEFS_GIT_PREFIX) or not git_path.endswith(".py"):
        return None
    target = git_path.removeprefix(DEFS_GIT_PREFIX)
    target_name = PurePosixPath(target).name
    if target_name.startswith("test_") or target_name in {"__init__.py", "conftest.py"}:
        return None

    defs_root = repo_root / DEFS_GIT_PREFIX
    if not (defs_root / target).is_file():
        return None
    index = reference_index or RepositoryReferenceIndex(
        defs_root,
        module_prefixes=("tests.integration.defs", "defs"),
    )
    importers = index.direct_importers(target)
    if not importers.complete or not importers.paths:
        return None
    if any(not PurePosixPath(path).name.startswith("test_") for path in importers.paths):
        return None
    return list(importers.paths)


def _scope_start_line(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """First line owned by `node`, decorators included.

    `node.lineno` points at the `def` / `class` keyword, so decorators sit
    above it. A decorator edit belongs to what it decorates — a
    `@parametrize` change affects that test, a class-level
    `@skip_pre_blackwell` affects that class — so folding the decorator
    lines into the node's range keeps them off module scope.
    """
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


def _map_lines_to_pytest_scopes(content: str, line_numbers: set[int]) -> Optional[set[str]]:
    """Resolve each line to its enclosing pytest scope.

    Returns scope strings — `test_X` (top-level), `TestC::test_m` (class
    method), or `TestC` (class body, e.g. `setup_method`). Returns None
    if any line is module-level / outside any `Test*` class — caller
    falls back to file-level narrowing.
    """
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return None

    line_to_scope: dict[int, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("test"):
                continue
            end = node.end_lineno or node.lineno
            for ln in range(_scope_start_line(node), end + 1):
                line_to_scope[ln] = node.name
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("Test"):
                continue
            class_end = node.end_lineno or node.lineno
            for ln in range(_scope_start_line(node), class_end + 1):
                line_to_scope[ln] = node.name
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not child.name.startswith("test"):
                        continue
                    method_end = child.end_lineno or child.lineno
                    method_scope = f"{node.name}::{child.name}"
                    for ln in range(_scope_start_line(child), method_end + 1):
                        line_to_scope[ln] = method_scope

    scopes: set[str] = set()
    for ln in line_numbers:
        scope = line_to_scope.get(ln)
        if scope is None:
            return None
        scopes.add(scope)
    return scopes if scopes else None


def _diff_has_deletions(diff: str) -> bool:
    """True if any `-` content line (not the `---` file header) appears."""
    for line in diff.splitlines():
        if not line or line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("-"):
            return True
    return False


def _yaml_top_key(raw: str) -> Optional[str]:
    """The key of an unindented `<key>:` line, else None."""
    if not raw or raw[0].isspace() or raw.lstrip().startswith("#"):
        return None
    stripped = raw.split("#", 1)[0].rstrip()
    return stripped[:-1].strip().strip("'\"") if stripped.endswith(":") else None


def _yaml_top_keys_for_lines(content: str, line_numbers: set[int]) -> set[str]:
    """Return the set of top-level YAML keys whose section contains any line in `line_numbers`.

    A "top-level key" is an unindented line of the form `<key>:`
    (optional trailing comment).
    """
    keys: list[Optional[str]] = []
    current: Optional[str] = None
    for raw in content.splitlines():
        key = _yaml_top_key(raw)
        if key is not None:
            current = key
        keys.append(current)
    return {keys[i - 1] for i in line_numbers if 1 <= i <= len(keys) and keys[i - 1]}


def _yaml_all_top_keys(content: str) -> set[str]:
    """Every top-level key in the file."""
    return {k for k in (_yaml_top_key(raw) for raw in content.splitlines()) if k}


def _yaml_top_keys_from_deletions(diff: str) -> Optional[set[str]]:
    """Top-level YAML keys owning each `-` line, read from the pre-image.

    A deleted section's own key line is itself a `-` line, so the
    pre-image view resolves it directly — which the post-image cannot,
    since the section is gone. Returns None when any `-` line's owning
    key is not visible in its hunk (only 3 context lines are guaranteed),
    so the caller can fall back.
    """
    keys: set[str] = set()
    current: Optional[str] = None
    for sign, body in iter_diff_pre_image(diff):
        if sign == "@":
            current = None
            continue
        key = _yaml_top_key(body)
        if key is not None:
            current = key
        if sign != "-" or not body.strip() or body.lstrip().startswith("#"):
            continue
        if current is None:
            return None
        keys.add(current)
    return keys or None


def _py_class_scopes_from_deletions(diff: str) -> Optional[set[str]]:
    """`Test*` classes owning each `-` line, read from the pre-image.

    A deleted class's own `class` statement is itself a `-` line, so the
    pre-image view resolves it where the post-image cannot. Attribution
    stops at class level: a method-level walk would have to guess which
    `def` a stray decorator line belongs to, and class level is already
    narrow enough to matter. Returns None when any `-` line has no
    enclosing `Test*` class visible in its hunk (module scope, imports,
    helpers), so the caller can fall back.
    """
    scopes: set[str] = set()
    cls: Optional[tuple[str, int]] = None
    pending = False  # `-` decorator lines awaiting the class they decorate
    for sign, body in iter_diff_pre_image(diff):
        if sign == "@":
            cls, pending = None, False
            continue
        stripped = body.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(body) - len(body.lstrip())
        match = _CLASS_RE.match(stripped)
        if match is not None:
            cls = (match.group(1), indent) if match.group(1).startswith("Test") else None
        elif cls is not None and indent <= cls[1]:
            cls = None
        if sign != "-":
            continue
        if cls is None:
            # A decorator can precede the class statement it decorates.
            if stripped.startswith("@"):
                pending = True
                continue
            return None
        scopes.add(cls[0])
        pending = False
    return None if pending else (scopes or None)


class TestsDefRule(Rule):
    name = "testdef"
    needs_diff_for: tuple[str, ...] = ("tests/**/*",)

    def __init__(
        self,
        yaml_index: YAMLIndex,
        stages: dict[str, Stage],
        repo_root: Path,
    ) -> None:
        self.yaml_index = yaml_index
        self._stages_by_yaml = stages_by_yaml_stem(stages)
        self._repo_root = repo_root
        self._reference_index = RepositoryReferenceIndex(
            repo_root / DEFS_GIT_PREFIX,
            module_prefixes=("tests.integration.defs", "defs"),
        )
        self._test_module_references = RepositoryReferenceIndex(
            repo_root,
            module_prefixes=(
                "tests",
                "tests.unittest",
                "tests.integration",
                "tests.integration.defs",
            ),
        )
        self._total_blocks = len(yaml_index.blocks)
        self._acc_class_indexes: Optional[tuple[dict[str, list[str]], dict[str, list[str]]]] = None
        self._acc_reference_consumers: dict[str, set[str]] = {}
        self._acc_test_methods: set[str] = set()
        self._acc_source_texts: tuple[str, ...] = ()

    def _compute_anchors(
        self, git_path: str, yaml_path: str, diff: str, raw_diff: str | None = None
    ) -> list[str]:
        """Return lookup anchors for one file.

        Python helpers use direct static, L0-covered test importers when safe.
        Other files fall back to file-level when no diff, file unreadable
        or not UTF-8, AST parse fails, or any line is module-level.
        accuracy/references/*.yaml diffs are refined to per-test-class
        anchors via the model-name mapping.
        """
        if git_path in _MOE_SHARED_TEST_HELPERS:
            # Keep directory coverage if a helper disappears or another helper imports it.
            if not (self._repo_root / git_path).is_file():
                return [yaml_path]
            anchors = []
            for path in sorted(self._test_module_references.static_importer_paths(git_path)):
                if not path.startswith("tests/unittest/") or not Path(path).name.startswith(
                    "test_"
                ):
                    return [yaml_path]
                key = self.yaml_index.git_path_to_yaml_key(path)
                if not key or not self.yaml_index.find_match_for_path(key):
                    return [yaml_path]
                anchors.append(key)
            return anchors or [yaml_path]
        if git_path in MODELING_V2_TEST_GROUPS and not Path(git_path).name.startswith("test_"):
            return [yaml_path]
        import_consumers = _direct_test_importers(
            self._repo_root,
            git_path,
            self._reference_index,
        )
        if import_consumers is not None:
            import_consumers = [
                QA_PERF_FUNCTIONAL_TEST
                if f"{DEFS_GIT_PREFIX}{consumer}" in QA_PERF_HARNESS_SOURCES
                else consumer
                for consumer in import_consumers
            ]
        if (
            import_consumers is not None
            and lookup_paths_into_block_filters(self.yaml_index, import_consumers)[0]
        ):
            return import_consumers
        if git_path.startswith(ACCURACY_REFS_PREFIX) and git_path.endswith((".yaml", ".yml")):
            return self._compute_accuracy_reference_anchors(git_path, yaml_path, diff)
        if not diff:
            return [yaml_path]
        try:
            content = (self._repo_root / git_path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return [yaml_path]
        if _diff_has_deletions(diff):
            # Raw hunks retain the original line counts and deleted blank lines.
            # Normalized selection diffs cannot reliably reconstruct the source.
            pre_source = reconstruct_diff_pre_image(content, raw_diff or diff)
            if pre_source is not None:
                deleted_lines: set[int] = set()
                old_line = 0
                for line in (raw_diff or diff).splitlines():
                    match = re.match(r"@@ -(\d+)", line)
                    if match is not None:
                        old_line = int(match.group(1))
                    elif line.startswith(("---", "+++")):
                        continue
                    elif line.startswith("-"):
                        if line[1:].strip() and not line[1:].lstrip().startswith("#"):
                            deleted_lines.add(old_line)
                        old_line += 1
                    elif line.startswith(" "):
                        old_line += 1
                deleted_scopes = _map_lines_to_pytest_scopes(pre_source, deleted_lines)
                added_lines = iter_diff_added_post_line_numbers(diff)
                added_scopes = (
                    _map_lines_to_pytest_scopes(content, added_lines) if added_lines else set()
                )
                if deleted_scopes is None or added_scopes is None:
                    return [yaml_path]
                scopes = deleted_scopes | added_scopes
                return [
                    f"{yaml_path}::{scope}"
                    for scope in sorted(scopes)
                    if "::" not in scope or scope.partition("::")[0] not in scopes
                ]
            return self._recover_deleted_scope_anchors(yaml_path, content, diff)
        line_numbers = iter_diff_post_line_numbers(diff)
        if not line_numbers:
            return [yaml_path]
        scopes = _map_lines_to_pytest_scopes(content, line_numbers)
        if scopes is None:
            return [yaml_path]
        return [f"{yaml_path}::{s}" for s in sorted(scopes)]

    def _recover_deleted_scope_anchors(self, yaml_path: str, content: str, diff: str) -> list[str]:
        """Combine post-image scopes for `+` lines with pre-image scopes for `-` lines.

        Used when complete pre-image reconstruction is unavailable.
        Reading deleted lines from hunk-local class context avoids
        attributing them to an adjacent surviving post-image scope.
        """
        if not _diff_has_deletions(diff):
            return [yaml_path]
        deleted_scopes = _py_class_scopes_from_deletions(diff)
        if deleted_scopes is None:
            return [yaml_path]
        scopes = set(deleted_scopes)
        added = iter_diff_added_post_line_numbers(diff)
        if added:
            added_scopes = _map_lines_to_pytest_scopes(content, added)
            if added_scopes is None:
                return [yaml_path]
            scopes |= added_scopes
        return [f"{yaml_path}::{s}" for s in sorted(scopes)]

    def _compute_accuracy_reference_anchors(
        self, git_path: str, yaml_path: str, diff: str
    ) -> list[str]:
        """Map a `references/<dataset>.yaml` diff to per-test anchors.

        Top-level YAML keys name what the section is a reference for:
        a HF model in most files, a `TestC::test_m` id or a literal
        reference key in `acceptance_length.yaml`. They resolve to anchors
        under `accuracy/`, whose lineage walk then matches every
        parametrization. Falls back to `[yaml_path]` (→ dir walk-up to
        `accuracy/`) when the changed sections can't be resolved.

        Each side of the diff is read from the image that can actually
        answer for it: `+` lines from the post-image, `-` lines from the
        diff's own pre-image view. Anchoring a `-` line to the next
        surviving post-image line would misattribute it — deleting
        `ModelA:` and its body lands those lines on `ModelB:`.

        An empty anchor list is a zero-impact claim rather than a
        failure. That is only sound when the sections are gone from the
        post-PR YAML and their keys are absent from accuracy test sources
        — the shape of a test-pruning PR, which drops a reference and its
        test together. Otherwise the file-level fallback is retained.
        """
        if not diff:
            return [yaml_path]
        try:
            content = (self._repo_root / git_path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return [yaml_path]

        changed_keys: set[str] = set()
        if _diff_has_deletions(diff):
            deleted_keys = _yaml_top_keys_from_deletions(diff)
            if deleted_keys is None:
                return [yaml_path]
            changed_keys |= deleted_keys
        added = iter_diff_added_post_line_numbers(diff)
        if added:
            changed_keys |= _yaml_top_keys_for_lines(content, added)
        if not changed_keys:
            return [yaml_path]

        anchors: set[str] = set()
        unresolved_keys: set[str] = set()
        for key in changed_keys:
            key_anchors = self._reference_key_anchors(key)
            if key_anchors:
                anchors.update(key_anchors)
            else:
                unresolved_keys.add(key)
        if unresolved_keys and (
            unresolved_keys & _yaml_all_top_keys(content)
            or self._accuracy_sources_contain_any(unresolved_keys)
        ):
            return [yaml_path]
        return sorted(anchors)

    def _reference_key_anchors(self, key: str) -> list[str]:
        """Anchors for one reference-YAML top-level key.

        A `TestC::test_m` key selects a method only when it is defined on
        the class. Otherwise the class is retained, including inherited
        tests, and namespace consumers are included as well.
        Other acceptance keys select every consumer of their namespace,
        including variants constructed by appending a suffix to another key.
        Module-level constants and helpers select the whole test file.
        Variant names are not interpreted as pytest method names.
        """
        match = _TEST_ID_KEY_RE.match(key)
        if match is None:
            anchors = list(self._accuracy_model_to_classes().get(key, ()))
        else:
            class_name, method = match.groups()
            anchors = []
            for qualified in self._accuracy_class_to_paths().get(class_name, ()):
                method_anchor = f"{qualified}::{method}"
                if method_anchor in self._acc_test_methods:
                    anchors.append(method_anchor)
                else:
                    anchors.append(qualified)
                    anchors.extend(self._acc_reference_consumers.get(class_name, ()))
        namespace, separator, _ = key.partition("::")
        return sorted(set(anchors)) or (
            sorted(self._acc_reference_consumers.get(namespace, ())) if separator else []
        )

    def _accuracy_model_to_classes(self) -> dict[str, list[str]]:
        """HF model name → list of `accuracy/test_X.py::ClassName`."""
        return self._scan_accuracy_classes()[0]

    def _accuracy_class_to_paths(self) -> dict[str, list[str]]:
        """Test class name → list of `accuracy/test_X.py::ClassName`.

        A class name can appear in several modules (e.g. `TestKimiK3` in
        both the text and multimodal accuracy files), so every definition
        is kept.
        """
        return self._scan_accuracy_classes()[1]

    def _accuracy_sources_contain_any(self, keys: set[str]) -> bool:
        """Return whether any changed reference key appears in an accuracy test source."""
        self._scan_accuracy_classes()
        return any(key in source for source in self._acc_source_texts for key in keys)

    def _scan_accuracy_classes(self) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Cached recursive AST scan of accuracy tests for classes and reference literals.

        Returns (model name → qualified classes, class name → qualified
        classes). The first index is keyed by the literal
        `MODEL_NAME = "<hf>"` assignment; classes without one appear only
        in the second.
        """
        if self._acc_class_indexes is not None:
            return self._acc_class_indexes
        by_model: dict[str, list[str]] = {}
        by_class: dict[str, list[str]] = {}
        source_texts: list[str] = []
        acc_dir = self._repo_root / ACCURACY_DIR
        if acc_dir.is_dir():
            for py in sorted(acc_dir.rglob("test_*.py")):
                try:
                    source = py.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                source_texts.append(source)
                try:
                    tree = ast.parse(source)
                except (SyntaxError, ValueError):
                    continue
                rel = py.relative_to(self._repo_root / DEFS_GIT_PREFIX).as_posix()
                for node in tree.body:
                    consumer = (
                        f"{rel}::{node.name}"
                        if isinstance(node, ast.ClassDef) and node.name.startswith("Test")
                        else rel
                    )
                    for value in ast.walk(node):
                        if (
                            isinstance(value, ast.Constant)
                            and isinstance(value.value, str)
                            and "::" in value.value
                        ):
                            namespace = value.value.partition("::")[0]
                            self._acc_reference_consumers.setdefault(namespace, set()).add(consumer)
                    if not isinstance(node, ast.ClassDef) or not node.name.startswith("Test"):
                        continue
                    qualified = f"{rel}::{node.name}"
                    by_class.setdefault(node.name, []).append(qualified)
                    self._acc_test_methods.update(
                        f"{qualified}::{child.name}"
                        for child in node.body
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and child.name.startswith("test")
                    )
                    for child in node.body:
                        if not isinstance(child, ast.Assign):
                            continue
                        if not any(
                            isinstance(t, ast.Name) and t.id == "MODEL_NAME" for t in child.targets
                        ):
                            continue
                        v = child.value
                        if isinstance(v, ast.Constant) and isinstance(v.value, str):
                            by_model.setdefault(v.value, []).append(qualified)
                            break
        self._acc_source_texts = tuple(source_texts)
        self._acc_class_indexes = (by_model, by_class)
        return self._acc_class_indexes

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        candidates = [
            f
            for f in pr.changed_files
            if f.startswith("tests/") and not is_out_of_scope(f) and not is_docs_path(f)
        ]
        if not candidates:
            return None

        block_filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        narrowed: set[str] = set()
        handled: set[str] = set()
        out_of_namespace: set[str] = set()
        no_match: set[str] = set()

        for git_path in candidates:
            yaml_path = self.yaml_index.git_path_to_yaml_key(git_path)
            qa_perf = git_path in QA_PERF_HARNESS_SOURCES
            basename = PurePosixPath(git_path).name
            is_test_module = basename.startswith("test_") and basename.endswith(".py")
            importer_anchors = []
            if is_test_module:
                for path in sorted(self._test_module_references.static_importer_paths(git_path)):
                    if path.startswith("tests/") and PurePosixPath(path).name.startswith("test_"):
                        if anchor := self.yaml_index.git_path_to_yaml_key(path):
                            importer_anchors.append(anchor)
            if (
                not qa_perf
                and git_path.startswith(DEFS_GIT_PREFIX)
                and git_path.endswith(".py")
                and not basename.startswith("test_")
                and basename not in {"__init__.py", "conftest.py"}
            ):
                importers = self._reference_index.direct_importers(
                    git_path.removeprefix(DEFS_GIT_PREFIX)
                )
                qa_perf = any(
                    f"{DEFS_GIT_PREFIX}{consumer}" in QA_PERF_HARNESS_SOURCES
                    for consumer in importers.paths
                )
            if qa_perf:
                qa_blocks, _ = lookup_paths_into_block_filters(
                    self.yaml_index, [QA_PERF_FUNCTIONAL_TEST]
                )
                if not qa_blocks:
                    # Without the CPU harness test, narrowing cannot protect QA execution.
                    return None
            if yaml_path is None and not qa_perf and not importer_anchors:
                if is_test_module:
                    # An unregistered test module with no identified L0 importer
                    # contributes no test anchors.
                    handled.add(git_path)
                    no_match.add(git_path)
                    continue
                # conftest / __init__ / helper / data can carry shared pytest
                # state. Leave them unclaimed for coverage's AST dependency
                # checks; shared fixture/hook/state changes still fall back.
                out_of_namespace.add(git_path)
                continue
            handled.add(git_path)
            diff = pr.diffs.get(git_path, "")
            file_bf = None
            if git_path == MODEL_PATHS:
                consumers = _direct_test_importers(self._repo_root, git_path, self._reference_index)
                if consumers is not None:
                    try:
                        source = (self._repo_root / git_path).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        source = ""
                    file_bf = model_path_filters(
                        self._repo_root,
                        source,
                        pr.raw_diffs.get(git_path, diff),
                        consumers,
                        self.yaml_index,
                    )
            if file_bf is None:
                anchors = (
                    self._compute_anchors(git_path, yaml_path, diff, pr.raw_diffs.get(git_path))
                    if yaml_path is not None
                    else []
                )
                include_group = anchors == [yaml_path] or git_path in _MOE_SHARED_TEST_HELPERS
                # Package-file anchors keep directory scopes at their own level.
                group_anchors = [
                    path if path.endswith(".py") else f"{path}/__init__.py"
                    for path in MODELING_V2_TEST_GROUPS.get(git_path, ())
                ]
                if include_group:
                    anchors = list(dict.fromkeys([*anchors, *group_anchors]))
                file_bf, _ = lookup_paths_into_block_filters(
                    self.yaml_index, [*anchors, *importer_anchors]
                )
                if group_anchors and not include_group:
                    group_bf, _ = lookup_paths_into_block_filters(self.yaml_index, group_anchors)
                    for key, prefixes in group_bf.items():
                        # A scoped anchor still runs a whole registered directory. Keep
                        # its associations without widening blocks with precise entries.
                        if not _has_directory_entry(file_bf.get(key, prefixes)):
                            continue
                        dst = file_bf.setdefault(key, {})
                        for prefix, ids in prefixes.items():
                            dst.setdefault(prefix, set()).update(ids)
            if qa_perf:
                for key, prefix_to_ids in qa_blocks.items():
                    dst = file_bf.setdefault(key, {})
                    for prefix, ids in prefix_to_ids.items():
                        dst.setdefault(prefix, set()).update(ids)
            if not file_bf:
                # In-namespace but no YAML entry covers this path → no
                # narrow contribution; claimed as noop.
                no_match.add(git_path)
                continue
            narrowed.add(git_path)
            for key, prefix_to_ids in file_bf.items():
                dst = block_filters.setdefault(key, {})
                for prefix, ids in prefix_to_ids.items():
                    dst.setdefault(prefix, set()).update(ids)

        if not handled:
            # All candidates were out-of-namespace → don't claim; fallback.
            return None

        if not block_filters:
            # Every claimed (in-namespace) path had no covering YAML entry:
            # the rule fired and decided no test-selection impact.
            return RuleResult(
                handled_files=handled,
                affected_stages=set(),
                scope="noop",
                sanity_relevant=False,
                perfsanity_relevant=False,
                reason=f"testdef: {len(handled)} path(s) → no covering YAML entry",
            )

        if (
            self._total_blocks > 0
            and len(block_filters) >= self._total_blocks * BLAST_RADIUS_FRACTION
        ):
            return RuleResult(
                handled_files=handled,
                affected_stages=set(),
                scope=None,
                reason=(
                    f"testdef: blast-radius cap "
                    f"({len(block_filters)}/{self._total_blocks} blocks "
                    f">= {BLAST_RADIUS_FRACTION:.0%}); fallback"
                ),
            )

        affected_stages = resolve_affected_stages(
            block_filters, self.yaml_index, self._stages_by_yaml
        )
        sanity_relevant = any(stem == "l0_sanity_check" for stem, _ in block_filters)
        perfsanity_relevant = any("perf_sanity" in stem for stem, _ in block_filters)

        nonarrow_note = ""
        if no_match:
            nonarrow_note = f"; {len(no_match)} path(s) not in any L0 YAML"

        return RuleResult(
            handled_files=handled,
            affected_stages=affected_stages,
            scope="testdefonly",
            block_filters=block_filters,
            sanity_relevant=sanity_relevant,
            perfsanity_relevant=perfsanity_relevant,
            reason=(
                f"testdef: {len(narrowed)} path(s) → "
                f"{len(block_filters)} blocks, {len(affected_stages)} stages"
                f"{nonarrow_note}"
            ),
        )
