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

import re
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
L0_TEST = (REPO_ROOT / "jenkins" / "L0_Test.groovy").read_text()
L0_PARENT = (REPO_ROOT / "jenkins" / "L0_MergeRequest.groovy").read_text()
SLURM_RUN = (REPO_ROOT / "jenkins" / "scripts" / "slurm_run.sh").read_text()
DRY_RUN_DB = (
    REPO_ROOT / "tests" / "integration" / "test_lists" / "test-db" / "infra_dry_run.yml"
).read_text()


def _function_body(source: str, name: str, next_name: str) -> str:
    start = source.index(f"def {name}")
    return source[start : source.index(f"def {next_name}", start + len(name))]


class InfraDryRunPipelineTest(unittest.TestCase):
    def test_dry_run_allows_only_the_synthetic_pytest_target(self) -> None:
        expected = "test_infra_dry_run_benchmark.py::test_infra_dry_run_benchmark"
        targets = _function_body(L0_TEST, "getInfraDryRunPytestTargets", "isValidSlurmJobId")

        self.assertEqual(DRY_RUN_DB.count("::test_"), 1)
        self.assertIn(expected, DRY_RUN_DB)
        self.assertIn(f'expectedTarget =\n        "{expected}"', targets)
        self.assertIn("if (targets != [expectedTarget])", targets)
        self.assertIn("return targets", targets)

    def test_slurm_dry_run_preserves_agent_and_sbatch_dispatch(self) -> None:
        dispatch = _function_body(L0_TEST, "runLLMTestlistOnSlurm", "INFRA_DRY_RUN")
        agent = _function_body(L0_TEST, "runLLMTestlistWithAgent", "executeLLMTestOnSlurm")
        sbatch = _function_body(L0_TEST, "runLLMTestlistWithSbatch", "runLLMTestlistOnSlurm")

        self.assertIn("if (nodeCount > 1 || runWithSbatch)", dispatch)
        self.assertNotIn("isInfraDryRun() || nodeCount", dispatch)
        self.assertIn("runInDockerOnNodeMultiStage", agent)
        self.assertIn("runInEnrootOnNode", agent)
        self.assertIn("testList = INFRA_DRY_RUN_TEST_CONTEXT", sbatch)
        self.assertIn(
            "def infraDryRunTargets = getInfraDryRunPytestTargets(testListPathLocal)", sbatch
        )
        # eval launches append the targets to the pytest command; run_tests.py
        # launches pass them through slurm_run.sh as --pytest-target.
        self.assertIn("pytestCommandParts += infraDryRunTargets", sbatch)
        self.assertIn('export pytestTargets="$pytestTargets"', sbatch)
        self.assertIn('runTestsArgs+=(--pytest-target "$target")', SLURM_RUN)
        self.assertIn(
            'if [[ "${infraDryRun:-false}" == "true" || "$stageName" != *Disagg* ]]',
            SLURM_RUN,
        )

    def test_model_express_sbatch_stage_starts_the_services_before_the_tests(self) -> None:
        sbatch = _function_body(L0_TEST, "runLLMTestlistWithSbatch", "runLLMTestlistOnSlurm")
        on_slurm = _function_body(L0_TEST, "runLLMTestlistOnSlurm", "trimForStageList")
        services = (
            REPO_ROOT / "jenkins" / "scripts" / "slurm_model_express_services.sh"
        ).read_text()

        self.assertIn("def modelExpress = isModelExpressStage(stageName)", sbatch)
        # Only sbatch jobs start the services, so a ModelExpress stage without sbatch is refused.
        self.assertRegex(
            on_slurm, r"if \(isModelExpressStage\(stageName\) && !runWithSbatch\) \{[^}]*\berror "
        )
        # The script goes up with the other job files. Every credentials file that reaches the
        # node is the Artifactory credential, and the service images get it only when one of them
        # is on its host: a registry that rejects the credentials it is sent fails the pull.
        self.assertIn(
            "jobFiles += [[local: scriptMxServicesLocalPath, remote: scriptMxServicesPathNode,",
            sbatch,
        )
        self.assertEqual(
            set(
                re.findall(r'jobFiles \+= \[\[local: (\w+), remote: "[^"]*/\.credentials"', sbatch)
            ),
            {"credsLocal"},
        )
        self.assertRegex(
            sbatch,
            r"if \(modelExpress && ARTIFACTORY_DOCKER_HOST in mxImageHosts\) \{\n\s*"
            r'jobFiles \+= \[\[local: credsLocal, remote: "\$\{mxEnrootConfigDirNode\}/\.credentials"',
        )
        # Only the service steps overlap: the test step stays a normal step, so it gets every
        # GPU of the job. No code from the test step's argument list to its srun line adds the
        # option.
        test_step = sbatch[sbatch.index("def srunArgs = [") :]
        test_step = test_step[: test_step.index("\n", test_step.index("srun --kill-on-bad-exit=1"))]
        test_step_code = re.sub(r"//[^\n]*", "", test_step)
        self.assertIn('${srunArgs.join(" ")}', test_step_code)
        self.assertNotIn("--overlap", test_step_code)
        launch_definition = 'mxServicesLaunch = """'
        launch_start = sbatch.index(launch_definition) + len(launch_definition)
        launch = sbatch[launch_start : sbatch.index('"""', launch_start)]
        # A bare call, so a failed start fails the job before the test step.
        self.assertRegex(launch, r"(?m)^\s*mx_services_start\s*$")
        self.assertLess(
            sbatch.index("${mxServicesLaunch}"), sbatch.index("srun --kill-on-bad-exit=1")
        )
        self.assertIn("-name 'model_express*'", sbatch)
        self.assertEqual(services.count("env -u BASH_ENV srun --overlap "), 2)
        start = services.index("mx_services_start() {")
        start_body = services[start : services.index("\n}\n", start)]
        for name in (
            "MODEL_EXPRESS_URL",
            "TRTLLM_MX_E2E_REQUIRED",
            "MX_METADATA_PORT",
            "MX_WORKER_GRPC_PORT",
        ):
            self.assertIn(f"export {name}=", start_body)

    def test_parent_dry_run_is_opt_in_non_fail_fast_and_collects_results(self) -> None:
        helper = _function_body(L0_PARENT, "launchInfraDryRunTestJob", "launchStages")

        self.assertIn(
            "(INFRA_DRY_RUN): (params.InfraDryRun?.toString()?.toBoolean() ?: false)",
            L0_PARENT,
        )
        self.assertIn('"L0_Test-${arch}-Single-GPU"', helper)
        self.assertIn("'testPhase2StageName': ''", helper)
        self.assertIn(
            "def effectiveFailFast = testFilter[INFRA_DRY_RUN] ? false : enableFailFast",
            L0_PARENT,
        )
        self.assertIn("parallelJobs.failFast = effectiveFailFast", L0_PARENT)
        self.assertIn("collectTestResults(this, testFilter, globalVars)", L0_PARENT)

    def test_dry_run_skips_merge_request_diff_lookups(self) -> None:
        infra_dry_run_check = "(params.InfraDryRun?.toString()?.toBoolean() ?: false)"
        changed_files = _function_body(
            L0_PARENT, "getMergeRequestChangedFileList", "getMergeRequestOneFileChanges"
        )
        one_file_diff = _function_body(
            L0_PARENT, "getMergeRequestOneFileChanges", "getAutoTriggerTagList"
        )

        for body, empty_result in ((changed_files, "return []"), (one_file_diff, 'return ""')):
            with self.subTest(empty_result=empty_result):
                self.assertIn(f"if ({infra_dry_run_check} ||", body)
                self.assertLess(body.index(infra_dry_run_check), body.index("getMRChangedFile("))
                self.assertLess(body.index(empty_result), body.index("getMRChangedFile("))

    def test_docs_skip_results_only_after_a_successful_build(self) -> None:
        result_handler = _function_body(
            L0_TEST, "cacheErrorAndUploadResult", "createKubernetesPodConfig"
        )
        self.assertIn(
            'cacheErrorAndUploadResult(pipeline, "${key}", values[1], {}, true, attemptTag, '
            "isFinalAttempt, retryContext)",
            L0_TEST,
        )
        process_results = "boolean shouldProcessResults = !noResultIfSuccess || stageIsFailed"
        process_results_branch = "if (shouldProcessResults) {"
        self.assertIn(f"{process_results}\n            {process_results_branch}", result_handler)
        self.assertLess(
            result_handler.index(process_results_branch),
            result_handler.index('junit(testResults: "${stageName}/results*.xml")'),
        )

    def test_failure_evidence_match_is_logged_before_caching(self) -> None:
        classifier = _function_body(L0_TEST, "classifyFailure", "preservePrimaryFailure")

        self.assertIn("[FAILURE-EVIDENCE]", classifier)
        self.assertIn("evidence.matchedQueryId", classifier)
        self.assertLess(
            classifier.index("[FAILURE-EVIDENCE]"),
            classifier.index("retryContext.failureEvidence = evidence"),
        )

    def test_run_tests_failure_preserves_infra_classification(self) -> None:
        platform = _function_body(
            L0_TEST, "runLLMTestlistOnPlatformImpl", "runLLMTestlistOnPlatform"
        )

        # The run_tests.py step must throw so its pytest timeout records can be read.
        self.assertNotIn("runTestsExitCode = sh(returnStatus", platform)
        self.assertIn("runTestsExitCode = shStepExitCode(e)", platform)
        self.assertIn("runTestsError = e", platform)
        # Test failures are classified from failure_evidence.log, never from the
        # step log, which also carries the failure-signature list.
        self.assertIn(
            "pipeline, runTestsError, stageName, retryContext?.scope ?: InfraFailure.K8S",
            platform,
        )
        self.assertNotIn("classifyFailure(", platform)
        classifier = _function_body(L0_TEST, "classifyRunTestsFailure", "preservePrimaryFailure")
        self.assertIn("failure_evidence.log", classifier)
        self.assertNotIn("collectOriginatingStepEvidence", classifier)
        throw_infra = platform.index("throw runTestsInfraFailure")
        self.assertLess(
            throw_infra,
            platform.index('error "Some tests still failed after rerun attempts'),
        )
        self.assertLess(
            platform.rindex("throw runTestsInfraFailure"),
            platform.index('error "Some tests failed and were not eligible for rerun'),
        )

    def test_sh_step_exit_code_is_parsed_from_the_step_error(self) -> None:
        helper = _function_body(L0_TEST, "shStepExitCode", "BUILD_CONFIGS")
        self.assertIn("@NonCPS", L0_TEST[: L0_TEST.index("def shStepExitCode")][-40:])
        self.assertIn("script returned exit code (\\d+)", helper)

    def test_post_actions_keep_interruptions_higher_priority_than_primary_failures(self) -> None:
        result_handler = _function_body(
            L0_TEST, "cacheErrorAndUploadResult", "createKubernetesPodConfig"
        )
        preserve_primary = _function_body(
            L0_TEST, "preservePrimaryFailure", "rememberAvoidedKubernetesHostNodes"
        )

        self.assertIn("caughtError = e\n        stageIsInterrupted = true", result_handler)
        self.assertIn("catch (Exception e)", preserve_primary)
        self.assertNotIn("catch (InterruptedException e)", preserve_primary)
        self.assertIn(
            "FailureClassifier.classify(e, InfraFailure.K8S) instanceof PipelineInterruption",
            preserve_primary,
        )
        self.assertLess(
            preserve_primary.index("instanceof PipelineInterruption) throw e"),
            preserve_primary.index("FailureClassifier.attachAgentLoss(primaryError, e)"),
        )

    def test_slurm_upload_skips_a_missing_result_directory(self) -> None:
        upload_results = _function_body(L0_TEST, "uploadResults", "getInfraDryRunPytestTargets")

        self.assertIn("if (!fileExists(stageName))", upload_results)
        self.assertLess(
            upload_results.index("if (!fileExists(stageName))"),
            upload_results.index('sh "tar -czvf results-${stageName}${postTag}.tar.gz'),
        )

    def test_cbts_parser_preserves_coverage_preflight_fields(self) -> None:
        parser = _function_body(
            L0_PARENT, "_cbtsParseSelectionResult", "getOssComplianceFileChanged"
        )

        self.assertIn(
            "coverage_residual_files: data.coverage_residual_files ?: []",
            parser,
        )
        self.assertIn(
            'coverage_decline_reason: data.coverage_decline_reason ?: ""',
            parser,
        )

        self.assertNotIn("data.coverage_dedup", parser)

    def test_cbts_selection_uses_merged_waives_without_a_separate_dedup_gate(self) -> None:
        preparation = _function_body(L0_PARENT, "preparation", "launchReleaseCheck")
        selection = _function_body(L0_PARENT, "getCbtsResult", "_cbtsMultiGpuLabelGateOpen")
        self.assertLess(preparation.index("mergeWaiveList("), preparation.index("getCbtsResult("))
        self.assertIn("targetBranchInfo.mergedWaives ?: false", preparation)
        self.assertIn('--merged-waives "$WORKSPACE/waives.txt"', selection)
        self.assertNotIn("gpu-dedup", selection)
        self.assertNotIn("TEST_STAGE_LIST", selection)

    def test_cbts_pin_policy_is_owned_by_python(self) -> None:
        audit = _function_body(L0_PARENT, "_cbtsCoverageAudit", "_cbtsPrNumber")

        self.assertIn("--resolve-pin cbts_db_pin.json", audit)
        self.assertIn("pinPlan.pin_upload_required", audit)
        self.assertIn("trtllm_utils.uploadArtifacts(", audit)
        self.assertNotIn("curl --noproxy", audit)

    def test_coverage_shards_reuse_only_individual_test_results(self) -> None:
        launch = _function_body(L0_TEST, "launchTestJobs", "launchTestJobsForImagesSanityCheck")
        self.assertRegex(
            launch,
            r"def reuseStage = key in testFilter\[REUSE_STAGE_LIST\]\s*"
            r'if \(reuseStage && testFilter\[CBTS_RESULT\]\?\.scope == "coverage"'
            r" && key\.endsWith\(CBTS_STAGE_SUFFIX\)\) \{\s*"
            r'echo "[^"]*"\s*reuseStage = false\s*\}\s*'
            r'if \(reuseStage\) \{\s*stage\("Skip - Reused"\)',
        )
        self.assertIn("def stageNamePattern = getTestReuseStagePattern(stageName)", L0_TEST)


if __name__ == "__main__":
    unittest.main()
