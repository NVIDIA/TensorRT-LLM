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
"""Pipeline source checks: multi-GPU stages run in the single-GPU job when the PR has the label."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
L0_PARENT = (REPO_ROOT / "jenkins" / "L0_MergeRequest.groovy").read_text()
L0_TEST = (REPO_ROOT / "jenkins" / "L0_Test.groovy").read_text()
FLAG = "MULTI_GPU_WITH_SINGLE_GPU"


def _function_body(source: str, name: str) -> str:
    start = source.index(f"def {name}(")
    return source[start : source.index("\ndef ", start + 1)]


def test_flag_is_declared_in_both_jobs_and_off_by_default() -> None:
    for source in (L0_PARENT, L0_TEST):
        assert f'def {FLAG} = "multi_gpu_with_single_gpu"' in source
        assert f"({FLAG}): false," in source


def test_flag_needs_a_pre_merge_pr_pipeline_and_a_confirmed_label() -> None:
    helper = _function_body(L0_PARENT, "getMultiGpuWithSingleGpu")
    label_check = helper.index("trtllm_utils.validatePRLabelApproval(")
    for guard in (
        "ENABLE_MULTI_GPU_WITH_SINGLE_GPU",
        "PostMerge",
        "GEN_POST_MERGE_BUILDS_ONLY",
        "INFRA_DRY_RUN",
        "GITHUB_PR_API_URL",
        "MULTI_GPU_FILE_CHANGED",
        "DISABLE_MULTI_GPU_TEST",
    ):
        assert helper.index(guard) < label_check, guard
    # The check fails closed: all three results must be true.
    assert "result.checkCompleted && result.labelExists && result.authorized" in helper
    assert '"ci: full pre-merge approved"' in helper[label_check:]


def test_flag_is_set_after_cbts_and_not_for_the_dry_run() -> None:
    setup = _function_body(L0_PARENT, "setupPipelineEnvironment")
    assignment = setup.index(f"testFilter[({FLAG})] = getMultiGpuWithSingleGpu(")
    assert setup.index("getCbtsResult(pipeline, testFilter, globalVars)") < assignment
    dry_run_branch = setup.index("if (testFilter[INFRA_DRY_RUN]) {")
    other_branch = setup.index("} else {", dry_run_branch)
    assert other_branch < assignment


def test_single_gpu_job_runs_multi_gpu_stages_after_writing_the_marker() -> None:
    start = L0_TEST.index("if (env.JOB_NAME ==~ /.*Single-GPU.*/) {")
    block = L0_TEST[start : L0_TEST.index("} else if (env.JOB_NAME ==~ /.*Multi-GPU.*/) {", start)]
    marker = block.index("Require ${archStr} Multi-GPU Testing")
    merge = block.index("singleGpuJobs += dgxJobs")
    run = block.index("runBranchesWithInfraDefer(this, singleGpuJobs")
    assert marker < merge < run
    assert f"if (testFilter[({FLAG})] && dgxJobs.size() > 0) {{" in block


@pytest.mark.parametrize("arch", ["x86_64", "SBSA"])
def test_parent_starts_no_multi_gpu_job_when_the_flag_is_set(arch: str) -> None:
    start = L0_PARENT.index(
        f'currentBuild.description?.contains("Require {arch} Multi-GPU Testing")'
    )
    branch = L0_PARENT[start : L0_PARENT.index(f'"L0_Test-{arch}-Multi-GPU"', start)]
    skip = branch.index("if (!requireMultiGpuTesting || multiGpuRanWithSingleGpu) {")
    assert (
        f"def multiGpuRanWithSingleGpu = requireMultiGpuTesting && testFilter[({FLAG})]" in branch
    )
    # The skip returns before the label gate and the multi-GPU Remote Run stage.
    assert skip < branch.index("requireMultiGpuApprovalLabel(pipeline, globalVars")
    assert (
        "return" in branch[skip : branch.index("requireMultiGpuApprovalLabel(pipeline, globalVars")]
    )
