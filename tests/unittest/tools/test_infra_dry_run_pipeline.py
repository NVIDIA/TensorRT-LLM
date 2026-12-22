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

import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import tomllib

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


def _slurm_run_installs(**env: str) -> bool:
    """Run the condition of the install block of slurm_run.sh in bash, with only `env` set."""
    start = SLURM_RUN.index('if [ -z "${MX_E2E_PEER_DIR:-}" ]')
    condition = SLURM_RUN[start : SLURM_RUN.index("; then\n", start)]
    result = subprocess.run(
        ["bash", "-c", f"{condition}; then echo install; fi"],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip() == "install"


def _extract_groovy_sh_steps(body: str) -> list[str]:
    """Extract literal sh triple-quoted and double-quoted scripts in order."""
    steps: list[str] = []
    pattern = re.compile(r'\bsh\s+"""(.*?)"""|\bsh\s+"((?:\\.|[^"\\])*)"', re.DOTALL)
    for match in pattern.finditer(body):
        if match.group(1) is not None:
            script = match.group(1).replace("\\\n", "").replace('\\"', '"').replace("\\\\", "\\")
        else:
            script = match.group(2).replace('\\"', '"').replace("\\\\", "\\")
        steps.append(script)
    return steps


def _run_agent_flow_pytest_steps(
    test_source: str,
    stage_name: str = "CPU-AgentFlow-UnitTest",
) -> tuple[int, ET.Element]:
    body = _function_body(L0_TEST, "runLLMAgentFlowTest", "generateTimeoutTestResultXml")
    all_steps = _extract_groovy_sh_steps(body)
    pytest_idx = next((i for i, step in enumerate(all_steps) if "python3 -m pytest" in step), None)
    if pytest_idx is None:
        raise AssertionError("runLLMAgentFlowTest has no pytest sh step")
    steps = all_steps[pytest_idx:]
    agent_flow_pyproject = tomllib.loads(
        (REPO_ROOT / "agent-flow" / "pyproject.toml").read_text(encoding="utf-8")
    )
    addopts = agent_flow_pyproject["tool"]["pytest"]["ini_options"]["addopts"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        agent_flow_root = tmp / "agent-flow"
        tests_dir = agent_flow_root / "tests"
        tests_dir.mkdir(parents=True)
        (agent_flow_root / "pyproject.toml").write_text(
            f"[tool.pytest.ini_options]\naddopts = {json.dumps(addopts)}\n",
            encoding="utf-8",
        )
        (tests_dir / "test_sample.py").write_text(test_source, encoding="utf-8")

        workspace = tmp / "workspace"
        stage_dir = workspace / stage_name
        stage_dir.mkdir(parents=True)

        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        python3_shim = bin_dir / "python3"
        python3_shim.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n',
            encoding="utf-8",
        )
        python3_shim.chmod(0o755)
        env = os.environ.copy()
        env.pop("PYTEST_ADDOPTS", None)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"

        exit_code = 0
        last_stderr = ""
        for step in steps:
            rendered = (
                step.replace("${agentFlowRoot}", str(agent_flow_root))
                .replace("${WORKSPACE}", str(workspace))
                .replace("${stageName}", stage_name)
                .replace("${deselect}", "")
            )
            if "${" in rendered or r"\$" in rendered:
                raise AssertionError(f"Unmodeled Groovy expansion in sh step:\n{rendered}")
            proc = subprocess.run(
                ["bash", "-e", "-c", rendered],
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            exit_code = proc.returncode
            last_stderr = proc.stderr
            if exit_code != 0:
                break

        xml_path = stage_dir / "results.xml"
        if not xml_path.is_file():
            raise AssertionError(
                f"Expected {xml_path} to be created (exit {exit_code}); stderr:\n{last_stderr}"
            )
        return exit_code, ET.parse(xml_path).getroot()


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
        # A dry run installs in slurm_run.sh, also on a disaggregated stage, whose real runs
        # install in a step of their own.
        self.assertTrue(_slurm_run_installs(stageName="DGX_H100-PyTorch-1"))
        self.assertFalse(_slurm_run_installs(stageName="GB200-Disagg-PerfSanity-1"))
        self.assertTrue(
            _slurm_run_installs(stageName="GB200-Disagg-PerfSanity-1", infraDryRun="true")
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
        test_step_srun = 'srun --kill-on-bad-exit=1 ${testStepArgs.join(" ")} '
        self.assertIn(test_step_srun, sbatch)
        test_step = sbatch[sbatch.index("def srunArgs = [") :]
        test_step = test_step[: test_step.index("\n", test_step.index(test_step_srun))]
        test_step_code = re.sub(r"//[^\n]*", "", test_step)
        self.assertIn("def testStepArgs = srunArgs", test_step_code)
        self.assertNotIn("--overlap", test_step_code)
        launch_definition = 'mxServicesLaunch = """'
        launch_start = sbatch.index(launch_definition) + len(launch_definition)
        launch = sbatch[launch_start : sbatch.index('"""', launch_start)]
        # A bare call, so a failed start fails the job before the test step.
        self.assertRegex(launch, r"(?m)^\s*mx_services_start\s*$")
        self.assertLess(sbatch.index("${mxServicesLaunch}"), sbatch.index(test_step_srun))
        self.assertIn("-name 'model_express*'", sbatch)
        # The service steps get neither the job's BASH_ENV nor its credentials, and the server
        # makes no downloads.
        self.assertIn("local serviceEnv=(-u BASH_ENV)", services)
        self.assertEqual(services.count('env "${serviceEnv[@]}"'), 2)
        self.assertIn('env "${serviceEnv[@]}" HF_HUB_OFFLINE=1', services)
        start = services.index("mx_services_start() {")
        start_body = services[start : services.index("\n}\n", start)]
        for name in (
            "MODEL_EXPRESS_URL",
            "TRTLLM_MX_E2E_REQUIRED",
            "MX_METADATA_PORT",
            "MX_WORKER_GRPC_PORT",
        ):
            self.assertIn(f"export {name}=", start_body)

    def test_two_node_model_express_stage_runs_one_pytest_and_a_peer_step(self) -> None:
        sbatch = _function_body(L0_TEST, "runLLMTestlistWithSbatch", "runLLMTestlistOnSlurm")
        node_args = _function_body(L0_TEST, "getNodeArgs", "getPytestBaseCommandLine")
        peer = (REPO_ROOT / "jenkins" / "scripts" / "slurm_model_express_peer.sh").read_text()
        services = (
            REPO_ROOT / "jenkins" / "scripts" / "slurm_model_express_services.sh"
        ).read_text()

        # Two nodes are the only multi-node ModelExpress jobs. Every ModelExpress Slurm stage,
        # multi-node ones included, sets runWithSbatch, which runLLMTestlistOnSlurm requires.
        self.assertIn("def mxTwoNodeMode = modelExpress && nodeCount == 2", sbatch)
        stages = re.findall(
            r'"([^"]*-ModelExpress-[^"]*)": \[("[^"]*", "l0_model_express"[^\]]*)\]', L0_TEST
        )
        slurm_stages = [(name, row) for name, row in stages if row.startswith('"auto:')]
        self.assertIn("GB300-8_GPUs-2_Nodes-PyTorch-ModelExpress-OnDemand-1", dict(slurm_stages))
        for name, row in slurm_stages:
            self.assertTrue(row.rstrip().endswith("true"), f"{name} does not set runWithSbatch")
        self.assertIn(
            "if (modelExpress && (nodeCount > 2 || disaggMultiNodeMode || aggMultiNodeMode))",
            sbatch,
        )
        # pytest runs once, as on one node: through run_tests.py, without
        # trtllm-llmapi-launch or a PMIx world, with one task and all GPUs per node.
        self.assertIn(
            'def useRunTests = (nodeCount <= 1 || mxTwoNodeMode) && !stageName.contains("PerfSanity")',
            sbatch,
        )
        self.assertEqual(sbatch.count("if (nodeCount > 1 && !mxTwoNodeMode) {"), 1)
        self.assertIn("if(nodeCount > 1 && !mxTwoNodeMode) {", sbatch)
        self.assertRegex(sbatch, r"getNodeArgs\([^\n]*, mxTwoNodeMode\)")
        self.assertIn('"--ntasks-per-node=${oneTaskPerNode ? 1 : gpusPerNode}"', node_args)
        # The peer step starts after the services and before the test step, which is pinned to
        # the batch host. The spool is not a model_express* folder, which the copy-back follows.
        two_node_start = sbatch.index('mxServicesLaunch += """')
        two_node = sbatch[two_node_start : sbatch.index("def scriptContent", two_node_start)]
        self.assertIn('export MX_E2E_PEER_DIR="${jobWorkspace}/mx_peer_spool"', two_node)
        self.assertIn('mx_peer_start ${srunArgs.join(" ")} ${scriptMxPeerPathNode}', two_node)
        # The emitted script runs the services, then the install on both nodes, then the peer
        # step, then pytest. The install and the peer launch follow the services launch, and
        # the script runs all of them before the test step.
        install_step = (
            'srun --kill-on-bad-exit=1 --nodes=2 --ntasks-per-node=1 ${srunArgs.join(" ")} '
            "${scriptInstallPathNode}"
        )
        services_launch = sbatch.index('mxServicesLaunch = """')
        launch_order = [
            services_launch,
            sbatch.index("mx_services_start", services_launch),
            sbatch.index('mxServicesLaunch += """', services_launch),
            sbatch.index(install_step, services_launch),
            sbatch.index("mx_peer_start ${srunArgs", services_launch),
            sbatch.index('def scriptContent = """', services_launch),
        ]
        self.assertEqual(launch_order, sorted(launch_order))
        script_start = launch_order[-1]
        script = sbatch[script_start : sbatch.index('""".replaceAll', script_start)]
        self.assertLess(
            script.index("${mxServicesLaunch}"),
            script.index('srun --kill-on-bad-exit=1 ${testStepArgs.join(" ")}'),
        )
        self.assertIn(
            'testStepArgs = ["--nodes=1", "--ntasks=1", "--nodelist=\\${SLURMD_NODENAME}"]',
            two_node,
        )
        self.assertIn(
            '${mxTwoNodeMode ? "export MX_SERVER_BIND=0.0.0.0" : ""}',
            sbatch,
        )
        self.assertRegex(
            sbatch,
            r"if \(mxTwoNodeMode\) \{\n\s*jobFiles \+= \[\[local: scriptMxPeerLocalPath, "
            r"remote: scriptMxPeerPathNode,",
        )
        # The services' EXIT trap stops the peer step first.
        stop = services.index("mx_services_stop() {")
        self.assertIn("    mx_peer_stop\n", services[stop : services.index("\n}\n", stop)])
        # Both steps clear the MPI and Slurm environment: each worker starts its own MPI world.
        # Before that, both apply the cluster's UCX rules, which read SLURM_CLUSTER_NAME.
        clear_env = SLURM_RUN.index('[ "${useRunTests:-false}" = "true" ]')
        self.assertLess(SLURM_RUN.index("    slurm_apply_cluster_ucx_env\n"), clear_env)
        peer_clear_env = peer.index("for v in ${!PMI@} ${!PMIX@} ${!MPI@} ${!OMPI@} ${!SLURM@}; do")
        self.assertLess(peer.index("\nslurm_apply_cluster_ucx_env\n"), peer_clear_env)
        # A rerun would hash the large checkpoint again and hold both nodes for another timeout.
        rerun_spec = importlib.util.spec_from_file_location(
            "test_rerun", REPO_ROOT / "jenkins" / "scripts" / "test_rerun.py"
        )
        test_rerun = importlib.util.module_from_spec(rerun_spec)
        rerun_spec.loader.exec_module(test_rerun)
        policy, _ = test_rerun.load_rerun_policy(
            "GB300-8_GPUs-2_Nodes-PyTorch-ModelExpress-OnDemand-1"
        )
        self.assertFalse(policy["rerun_enabled"])
        # Only the install step on both nodes installs the package, as on the disaggregated
        # stages. slurm_install.sh deletes the job's netrc once both nodes have downloaded, so
        # the netrc is gone before the peer step or the test step starts. A dry run does the same.
        for infra_dry_run in ("false", "true"):
            self.assertFalse(
                _slurm_run_installs(
                    stageName="GB300-8_GPUs-2_Nodes-PyTorch-ModelExpress-OnDemand-1",
                    infraDryRun=infra_dry_run,
                    MX_E2E_PEER_DIR="/job/mx_peer_spool",
                )
            )
        self.assertNotIn("slurm_install", peer)
        self.assertNotIn("netrc", peer)
        self.assertNotIn("netrc", services)
        peer_order = [
            peer.index('llmSrcNode="$(realpath "$resourcePathNode/TensorRT-LLM/src")"'),
            peer.index('source "$llmSrcNode/jenkins/scripts/slurm_env_setup.sh"'),
            peer.index('exec python3 "$modelExpressDefs/mx_peer_agent.py"'),
        ]
        self.assertEqual(peer_order, sorted(peer_order))
        self.assertRegex(
            peer,
            r'exec python3 "\$modelExpressDefs/mx_peer_agent\.py" \\\n\s*--spool "\$MX_E2E_PEER_DIR"'
            r' \\\n\s*--worker "\$modelExpressDefs/mx_e2e_worker\.py"',
        )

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

    def test_cbts_pin_policy_is_owned_by_python(self) -> None:
        audit = _function_body(L0_PARENT, "_cbtsCoverageAudit", "_cbtsPrNumber")

        self.assertIn("--resolve-pin cbts_db_pin.json", audit)
        self.assertIn("pinPlan.pin_upload_required", audit)
        self.assertIn("trtllm_utils.uploadArtifacts(", audit)
        self.assertNotIn("curl --noproxy", audit)

    def test_cbts_coverage_checks_job_switch_and_target_before_preparing_artifacts(self) -> None:
        audit = _function_body(L0_PARENT, "_cbtsCoverageAudit", "_cbtsPrNumber")

        switch = audit.index("env.CBTS_DISABLE_COVERAGE_SELECTION")
        disabled = audit.index("return _cbtsCoverageDecline(", switch)
        self.assertLess(disabled, audit.index("readJSON("))
        self.assertIn("readJSON(text: env.gitlabTriggerPhrase, returnPojo: true)", audit)
        self.assertIn(".get('target_branch') : null", audit)
        self.assertIn("env.gitlabTargetBranch ?: (env.gitlabBranch ?: botTargetBranch)", audit)
        self.assertNotIn("globalVars[TARGET_BRANCH]", audit)
        gate = audit.index('if (targetBranch != "main")')
        decline = audit.index(
            'return _cbtsCoverageDecline("Tier 2 supports PRs that target main only")', gate
        )
        self.assertLess(decline, audit.index("def prHead"))
        self.assertLess(decline, audit.index("trtllm_utils.writeArtifactoryNetrc("))
        self.assertLess(decline, audit.index("--resolve-pin"))

    def test_agent_flow_junit_suite_name_on_passing_run(self) -> None:
        exit_code, root = _run_agent_flow_pytest_steps("def test_pass():\n    assert True\n")
        suite = root.find("testsuite")
        self.assertEqual(exit_code, 0)
        self.assertIsNotNone(suite)
        assert suite is not None
        self.assertEqual(suite.get("name"), "CPU-AgentFlow-UnitTest")
        self.assertEqual(suite.get("tests"), "1")
        self.assertEqual(suite.get("failures"), "0")
        self.assertEqual(suite.get("errors"), "0")

    def test_agent_flow_junit_suite_name_preserved_on_test_failure(self) -> None:
        exit_code, root = _run_agent_flow_pytest_steps("def test_fail():\n    assert False\n")
        suite = root.find("testsuite")
        self.assertEqual(exit_code, 1)
        self.assertIsNotNone(suite)
        assert suite is not None
        self.assertEqual(suite.get("name"), "CPU-AgentFlow-UnitTest")
        self.assertEqual(suite.get("tests"), "1")
        self.assertEqual(suite.get("failures"), "1")

    def test_agent_flow_junit_suite_name_preserved_on_collection_error(self) -> None:
        exit_code, root = _run_agent_flow_pytest_steps('raise RuntimeError("boom")\n')
        suite = root.find("testsuite")
        self.assertEqual(exit_code, 2)
        self.assertIsNotNone(suite)
        assert suite is not None
        self.assertEqual(suite.get("name"), "CPU-AgentFlow-UnitTest")
        self.assertEqual(suite.get("errors"), "1")


if __name__ == "__main__":
    unittest.main()
