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
"""CppTestsRule — narrows CI when C++ GoogleTest files under `cpp/tests/` change.

Product libraries never link against `cpp/tests/`, and `Build.groovy` always
compiles `--extra-make-targets google-tests` in pre-merge. Standalone C/C++/CUDA
translation units under `cpp/tests/unit_tests/<group>/` map to their pytest
wrapper entries in `cpp/test_unit_tests.py` and `cpp/test_multi_gpu.py`. Shared
support files, headers, `CMakeLists.txt`, and non-TU resources under `cpp/tests/`
fall back to selecting all C++ test wrappers (`select_all_wrappers = True`) so
cross-directory `#include` or build-script coupling never misses a C++ stage.
Paths already claimed by `OutOfScopeRule` or `DocsRule` are skipped so their
`noop` / `docsonly` claims stay intact.
"""

from __future__ import annotations

from typing import Optional

from cbts.blocks import (
    Stage,
    YAMLIndex,
    _entry_in_filter_subtree,
    _entry_target,
    _strip_pytest_options,
    _target_in_filter_subtree,
    normalize_test_id,
)

from ._helpers import resolve_affected_stages, stages_by_yaml_stem
from .base import PRInputs, Rule, RuleResult
from .docs import is_docs_path
from .out_of_scope import is_out_of_scope

CPP_TESTS_PREFIX = "cpp/tests/"
UNIT_TESTS_PREFIX = "cpp/tests/unit_tests/"
UNIT_WRAPPER = "cpp/test_unit_tests.py"
MULTI_GPU_WRAPPER = "cpp/test_multi_gpu.py"

_TU_SUFFIXES: tuple[str, ...] = (".cpp", ".cc", ".cxx", ".cu", ".c")
_DIRECT_UNIT_GROUPS: frozenset[str] = frozenset({"common", "runtime", "thop"})

_STANDALONE_KERNEL_TARGETS: dict[str, tuple[str, ...]] = {
    "nvfp4ColdPageKernelsTest.cpp": (f"{UNIT_WRAPPER}::test_kv_cache_compression_unit_tests",),
    "fmhaHead104Test.cpp": (f"{UNIT_WRAPPER}::test_fmha_head104_unit_tests",),
    "moe/moeRebalanceHaloQTest.cu": (f"{UNIT_WRAPPER}::test_haloq_planner_unit_tests",),
}

_MULTI_GPU_SOURCE_MAP: dict[str, tuple[str, ...]] = {
    "mpiUtilsTest.cpp": (f"{MULTI_GPU_WRAPPER}::test_mpi_utils",),
    "kvCacheManagerV2HostMemNumaTest.cpp": (f"{MULTI_GPU_WRAPPER}::test_kv_cache_manager_v2_numa",),
    "cacheTransceiverTest.cpp": (f"{MULTI_GPU_WRAPPER}::test_cache_transceiver",),
    "userBufferTest.cpp": (f"{MULTI_GPU_WRAPPER}::test_user_buffer",),
    "ncclUtilsTest.cpp": (f"{MULTI_GPU_WRAPPER}::test_nccl_utils",),
    "kernels/allReduce/gemmAllReduceTest.cu": (f"{MULTI_GPU_WRAPPER}::test_fused_gemm_allreduce",),
    # Compiled by google-tests under ENABLE_MULTI_DEVICE, not invoked by an L0 wrapper.
    "kernels/allReduce/allReduceKernelTest.cu": (),
    "kernels/allReduce/allReduceFusionTest.cu": (),
    "kernels/allReduce/moeAllReduceFusionTest.cu": (),
}


def _targets_for_cpp_test_path(path: str) -> tuple[set[str], set[str], bool]:
    """Return `(unit_groups, exact_prefixes, select_all_wrappers)` for a `cpp/tests/` path."""
    if not path.startswith(UNIT_TESTS_PREFIX) or not path.endswith(_TU_SUFFIXES):
        return set(), set(), True
    sub = path[len(UNIT_TESTS_PREFIX) :]
    if "/" not in sub:
        return set(), set(), True
    group, _, rest = sub.partition("/")
    if group in _DIRECT_UNIT_GROUPS:
        return {group}, set(), False
    if group == "executor":
        if rest.startswith("bounce/"):
            return {"executor", "executor_bounce"}, set(), False
        return {"executor"}, set(), False
    if group == "batch_manager":
        extra = (
            {f"{MULTI_GPU_WRAPPER}::test_kv_cache_manager_v2_numa"}
            if rest == "kvCacheManagerV2PoisonCheck.cpp"
            else set()
        )
        return {"batch_manager"}, extra, False
    if group == "kernels":
        return {"kernels"}, set(_STANDALONE_KERNEL_TARGETS.get(rest, ())), False
    if group == "multi_gpu":
        if rest in _MULTI_GPU_SOURCE_MAP:
            return set(), set(_MULTI_GPU_SOURCE_MAP[rest]), False
        return set(), {MULTI_GPU_WRAPPER}, False
    return set(), set(), True


def _entry_matches(
    raw: str, unit_groups: set[str], exact_prefixes: set[str], all_wrappers: bool
) -> bool:
    canonical = _entry_target(raw)
    if not canonical:
        return False
    if all_wrappers:
        return (
            canonical == "cpp"
            or _target_in_filter_subtree(canonical, UNIT_WRAPPER)
            or _target_in_filter_subtree(canonical, MULTI_GPU_WRAPPER)
        )
    norm_no_opts = _strip_pytest_options(normalize_test_id(raw))
    if unit_groups:
        if norm_no_opts in ("cpp", UNIT_WRAPPER, f"{UNIT_WRAPPER}::test_unit_tests"):
            return True
        if any(
            norm_no_opts.startswith(f"{UNIT_WRAPPER}::test_unit_tests[{g}-") for g in unit_groups
        ):
            return True
    for pref in exact_prefixes:
        if _entry_in_filter_subtree(raw, pref) or (
            canonical in ("cpp", UNIT_WRAPPER, MULTI_GPU_WRAPPER)
            and _target_in_filter_subtree(pref, canonical)
        ):
            return True
    return False


class CppTestsRule(Rule):
    name = "cpp_tests"

    def __init__(self, yaml_index: YAMLIndex, stages: dict[str, Stage]) -> None:
        self.yaml_index = yaml_index
        self._stages_by_yaml = stages_by_yaml_stem(stages)

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        candidates = [
            p
            for p in pr.changed_files
            if p.startswith(CPP_TESTS_PREFIX) and not is_out_of_scope(p) and not is_docs_path(p)
        ]
        if not candidates:
            return None

        handled = set(candidates)
        unit_groups: set[str] = set()
        exact_prefixes: set[str] = set()
        all_wrappers = False
        for path in candidates:
            ug, ep, aw = _targets_for_cpp_test_path(path)
            unit_groups |= ug
            exact_prefixes |= ep
            all_wrappers = all_wrappers or aw

        block_filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        matched_blocks = []
        for block in self.yaml_index.blocks:
            for raw in block.tests:
                if _entry_matches(raw, unit_groups, exact_prefixes, all_wrappers):
                    key = (block.yaml_stem, block.block_index)
                    prefix = _strip_pytest_options(normalize_test_id(raw))
                    block_filters.setdefault(key, {}).setdefault(prefix, set()).add(raw)
            if (block.yaml_stem, block.block_index) in block_filters:
                matched_blocks.append(block)

        if not block_filters:
            return RuleResult(
                handled_files=handled,
                affected_stages=set(),
                scope="noop",
                sanity_relevant=False,
                perfsanity_relevant=False,
                reason=f"cpp_tests: {len(handled)} path(s) → no covering L0 YAML entry",
            )

        affected_stages = resolve_affected_stages(
            block_filters, self.yaml_index, self._stages_by_yaml
        )
        if not affected_stages and all(
            str((b.condition or {}).get("terms", {}).get("stage", "")) == "post_merge"
            for b in matched_blocks
        ):
            return RuleResult(
                handled_files=handled,
                affected_stages=set(),
                scope="noop",
                block_filters=block_filters,
                sanity_relevant=False,
                perfsanity_relevant=False,
                reason=(
                    f"cpp_tests: {len(handled)} path(s) → {len(block_filters)} post-merge-only "
                    f"block(s); compiled in build stage"
                ),
            )

        return RuleResult(
            handled_files=handled,
            affected_stages=affected_stages,
            scope="cpptestsonly",
            block_filters=block_filters,
            sanity_relevant=False,
            perfsanity_relevant=False,
            reason=(
                f"cpp_tests: {len(handled)} path(s) → "
                f"{len(block_filters)} blocks, {len(affected_stages)} stages"
            ),
        )
