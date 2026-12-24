/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

@Library(['bloom-jenkins-shared-lib@main', 'trtllm-jenkins-shared-lib@main']) _

import java.lang.InterruptedException
import groovy.transform.Field
import groovy.json.JsonOutput
import com.nvidia.bloom.KubernetesManager
import com.nvidia.bloom.Constants
import com.nvidia.bloom.CloudManager
import com.nvidia.bloom.SlurmConfig
import com.nvidia.bloom.SlurmCluster
import com.nvidia.bloom.SlurmPartition
import com.nvidia.bloom.Utils
import com.nvidia.bloom.ContainerRuntime
import com.nvidia.bloom.FailureEvidenceCollector
import com.nvidia.bloom.SshAuthMethod
import org.jenkinsci.plugins.workflow.cps.CpsThread
import org.jenkinsci.plugins.workflow.steps.FlowInterruptedException
import org.jsoup.Jsoup
import org.jenkinsci.plugins.pipeline.modeldefinition.Utils as jUtils
import trtllm.FailureClassifier
import trtllm.ContextDeath
import trtllm.LocalTimeout
import trtllm.exceptions.InfraFailure
import trtllm.exceptions.PipelineInterruption
import trtllm.exceptions.TrtllmCiException
import trtllm.exceptions.UserFailure

// LLM repository configuration
withCredentials([string(credentialsId: 'default-llm-repo', variable: 'DEFAULT_LLM_REPO')]) {
    LLM_REPO = env.gitlabSourceRepoHttpUrl ? env.gitlabSourceRepoHttpUrl : "${DEFAULT_LLM_REPO}"
}
LLM_ROOT = "llm"

ARTIFACT_PATH = env.artifactPath ? env.artifactPath : "sw-tensorrt-generic/llm-artifacts/${JOB_NAME}/${BUILD_NUMBER}"
UPLOAD_PATH = env.uploadPath ? env.uploadPath : "sw-tensorrt-generic/llm-artifacts/${JOB_NAME}/${BUILD_NUMBER}"
ENABLE_UPLOAD_TEST_RESULTS = params.enableUploadTestResults != null ? params.enableUploadTestResults : true

// Everything under llm-artifacts/ is published to and read from artifactory.nvidia.com alone, the
// location that the shared library names "aws". The paths above are in the legacy form, which
// the library and the read helper, jenkins/scripts/fetch_build_artifact.sh, map to that location.

// The locations of outputs under llm-artifacts/, from the shared library, which also maps legacy
// paths to them (trtllm_utils.llmArtifacts*). repo serves reads, lists, and uploads; localRepo
// is the local repository that deletes go to; and credential is the identity that publishes to
// and deletes from the location.
LLM_ARTIFACTS_LOCATIONS = trtllm_utils.llmArtifactsLocations()

// Describes a failed Artifactory request. status is the HTTP status, or "000" when no response
// arrived. A 401 or 403 names the credential that was sent and the permission that the request
// needs ("read", "deploy", or "delete").
def artifactoryFailureMessage(String location, String path, String status, String permission)
{
    def host = trtllm_utils.llmArtifactsHost(location)
    if (status in ["401", "403"]) {
        def credential = LLM_ARTIFACTS_LOCATIONS[location].credential
        def localRepo = LLM_ARTIFACTS_LOCATIONS[location].localRepo
        return "${host} rejected the credentials for ${path} (HTTP ${status}): the Artifactory " +
            "access token in credential '${credential}' needs renewal or lacks ${permission} permission on ${localRepo}."
    }
    if (!status || status == "000") {
        return "No response from ${host} for ${path}."
    }
    return "${host} answered HTTP status ${status} for ${path}."
}

// The upload target of a folder of this run's outputs, such as "test-results".
def testResultsDirTarget(String directory)
{
    return "${trtllm_utils.llmArtifactsRepoPath('aws', UPLOAD_PATH)}/${directory}/"
}

// Stage attempts, by stageName + postTag, whose checkpoints deleteProgressArtifact has deleted.
CHECKPOINT_DELETED = [] as Set

// Slurm agent stage attempts, by stageName + postTag, whose final archive was uploaded. Their
// dispatcher pod deletes their checkpoints once the agent's block returns, and only then, so that
// an attempt that stopped before its final upload keeps its checkpoints as its only result.
CHECKPOINT_DELETES_ON_DISPATCHER = [] as Set

// Stage attempts, by stageName + postTag, whose tests run code from the wheel being checked: the
// sanity tests of the "Run LLMAPI Test" step. No Artifactory credential may be in their container
// once that code has run, so their checkpoint watcher gets none: it prepares its snapshots and
// uploads no checkpoint, and the attempt's results reach Artifactory in its final archive alone.
CHECKPOINT_NETRC_WITHHELD = [] as Set

// Marks the current stage UNSTABLE and leaves the build result alone: an UNSTABLE test job counts
// as infra-incomplete to the parent pipeline, so a failed read must not set it.
def markStageUnstable(String reason)
{
    catchError(buildResult: 'SUCCESS', stageResult: 'UNSTABLE') {
        error(reason)
    }
}

// Uploads filePattern to a folder of this run's outputs, such as "test-results". A failed upload
// fails the step.
def uploadTestResult(String filePattern, String directory)
{
    trtllm_utils.uploadArtifacts(filePattern, testResultsDirTarget(directory), "aws")
}

// "Setup Environment" stashes jenkins/scripts/fetch_build_artifact.sh from the run's commit under
// this name, because test stages read build artifacts before they have a source tree.
FETCH_BUILD_ARTIFACT_STASH = "fetch-build-artifact"

// Exit codes of jenkins/scripts/fetch_build_artifact.sh that this pipeline acts on, by the
// names the helper gives them. tests/unittest/scripts/test_fetch_build_artifact.py checks
// that they match.
FETCH_ABSENT = 2
FETCH_TRANSFER_FAILED = 4

X86_64_TRIPLE = "x86_64-linux-gnu"
AARCH64_TRIPLE = "aarch64-linux-gnu"

// default package name
linuxPkgName = ( env.targetArch == AARCH64_TRIPLE ? "tensorrt-llm-sbsa-release-src-" : "tensorrt-llm-release-src-" ) + (env.artifactCommit ? env.artifactCommit : env.gitlabCommit) + ".tar.gz"

// Container configuration
// available tags can be found in: https://artifactory.nvidia.com/artifactory/sw-tensorrt-llm-docker-local/tensorrt-llm/
// [base_image_name]-[arch]-[os](-[python_version])-[trt_version]-[torch_install_type]-[stage]-[date]-[mr_id]
LLM_DOCKER_IMAGE = env.dockerImage ?: ""
X86_64_DOCKER_IMAGE = LLM_DOCKER_IMAGE.replace("aarch64", "x86_64").replace("sbsa", "x86_64")

// K8s secret in namespace sw-tensorrt for pulling from artifactory.nvidia.com
ARTIFACTORY_IMAGE_PULL_SECRET = "trtllm-artifactory"
ARTIFACTORY_DOCKER_HOST = "artifactory.nvidia.com"
// Read-only artifactory pull credentials
ARTIFACTORY_CREDENTIALS_ID = "trtllm-artifactory-credentials"
// Credential with which the read helper reads from artifactory.nvidia.com: the publishing
// credential, the one the pipelines publish build artifacts and test results with and that
// trtllm_utils.writeArtifactoryNetrc puts in the helper's netrc.
LLM_ARTIFACTS_CREDENTIALS_ID = LLM_ARTIFACTS_LOCATIONS.aws.credential
// Credential with which pip signs in to the index of internal packages, such as trt-test-db, on
// artifactory.nvidia.com, through trtllm_utils.installFromTensorrtPypi and
// downloadFromTensorrtPypi. The pull credential above cannot read that index.
TENSORRT_PYPI_CREDENTIALS_ID = LLM_ARTIFACTS_CREDENTIALS_ID

// Proxy for nvcr.io on artifactory.nvidia.com. Its "docker" repository does not proxy nvcr.io.
NVCR_PROXY_PREFIX = "${ARTIFACTORY_DOCKER_HOST}/nvcr-remote/"

// DLFW torch image
DLFW_IMAGE = "${NVCR_PROXY_PREFIX}nvidia/pytorch:26.11-py3"

MODEL_EXPRESS_VERSION = "0.5.1"
MODEL_EXPRESS_SERVER_IMAGE = "${NVCR_PROXY_PREFIX}nvidia/ai-dynamo/modelexpress-server:${MODEL_EXPRESS_VERSION}"
MODEL_EXPRESS_REDIS_IMAGE = "artifactory.pdx.nvidia.com/docker-remote/redis:7-alpine"

//Ubuntu base image
UBUNTU_24_04_IMAGE = "artifactory.pdx.nvidia.com/docker-remote/ubuntu:24.04"
UBUNTU_26_04_IMAGE = "artifactory.pdx.nvidia.com/docker-remote/ubuntu:26.04"
SANITY_CUDA_TOOLKIT_PKG = "cuda-toolkit-13-5"
SANITY_EXTRA_TORCH_ARGS = "torch==2.15.0+cu132 torchvision==0.29.2+cu132 --extra-index-url https://artifactory.nvidia.com/artifactory/api/pypi/pytorch-cuda-thirteen-two-remote/simple"

POD_TIMEOUT_SECONDS_TEST = env.podTimeoutSeconds ? env.podTimeoutSeconds : "21600"
POD_TIMEOUT_SECONDS_BUILD = env.podTimeoutSeconds ? env.podTimeoutSeconds : "43200"
POD_TIMEOUT_SECONDS_SLURM = env.podTimeoutSeconds ? env.podTimeoutSeconds : "79200"  // Use 22 hours to allow for 2 hour of buffer.

// Literals for easier access.
@Field
def TARNAME = "tarName"

@Field
def VANILLA_CONFIG = "Vanilla"

@Field
def SINGLE_DEVICE_CONFIG = "SingleDevice"

@Field
def LLVM_CONFIG = "LLVM"

@Field
def LINUX_AARCH64_CONFIG = "linux_aarch64"

@Field
def INFRA_DRY_RUN_TEST_CONTEXT = "infra_dry_run"

// Keep in sync with the EXIT_* codes in jenkins/scripts/run_tests.py.
@Field
def RUN_TESTS_EXIT_TESTS_FAILED = 1
@Field
def RUN_TESTS_EXIT_TESTS_NOT_RERUN = 4

// Exit code of a failed `sh` step, or null when the step failed for another reason.
@NonCPS
def shStepExitCode(Throwable error) {
    def match = (error?.message ?: "") =~ /script returned exit code (\d+)/
    return match.find() ? (match.group(1) as int) : null
}

@Field
def BUILD_CONFIGS = [
  // Vanilla TARNAME is used for packaging in runLLMPackage
  (VANILLA_CONFIG) : [(TARNAME) : "TensorRT-LLM.tar.gz"],
  (SINGLE_DEVICE_CONFIG) : [(TARNAME) : "single-device-TensorRT-LLM.tar.gz"],
  (LLVM_CONFIG) : [(TARNAME) : "llvm-TensorRT-LLM.tar.gz"],
  (LINUX_AARCH64_CONFIG) : [(TARNAME) : "TensorRT-LLM-GH200.tar.gz"],
]

// TODO: Move common variables to an unified location
// Only the NGC devel image check compiles a wheel in L0_Test.
BUILD_POD_RESOURCES = [
    "build":      [cpuRequest: 8, cpuLimit: 8, memoryRequest: "48Gi", memoryLimit: "96Gi"],
    "docs":       [cpuRequest: 6, cpuLimit: 8, memoryRequest: "16Gi", memoryLimit: "32Gi"],
    "agent-flow": [cpuRequest: 2, cpuLimit: 2, memoryRequest: "4Gi",  memoryLimit: "4Gi"],
]
BUILD_JOBS = "4"

SLURM_CORES_REQUEST = "500m"
SLURM_CORES_LIMIT = "1"
SLURM_MEMORY_REQUEST = "4Gi"
SLURM_MEMORY_LIMIT = "12Gi"

TESTER_CORES = "12"
TESTER_MEMORY = "96Gi"
FLASHINFER_CCACHE_DEFAULT = '${TRTLLM_FLASHINFER_CCACHE:-1}'

// Whole-core budget shared by pod CPU limits and CPU-only pytest thread limits.
TESTER_CPU_ONLY_CORES = "8"
// CPU the scheduler reserves for a CPU-only pod; the pod uses idle node CPU up to its limit.
TESTER_CPU_ONLY_CORES_REQUEST = "4"
TESTER_CPU_ONLY_MEMORY_REQUEST = "32Gi"
TESTER_CPU_ONLY_MEMORY_LIMIT = "64Gi"

CCACHE_DIR = env.targetArch == AARCH64_TRIPLE ?
    "/mnt/sw-tensorrt-pvc/scratch.trt_ccache/llm_ccache_aarch64" :
    "/mnt/sw-tensorrt-pvc/scratch.trt_ccache/llm_ccache"
MODEL_CACHE_DIR="/scratch.trt_llm_data/llm-models"

KITMAKER_CREDENTIALS_ID = env.kitmakerCredentialsId ? env.kitmakerCredentialsId : "svc_tensorrt_kitmaker_api_token"
KITMAKER_DRY_RUN_PIC_EMAIL = env.kitmakerDryRunPicEmail ? env.kitmakerDryRunPicEmail : "kefu@nvidia.com"
KITMAKER_PUBLISH_TO = env.kitmakerPublishTo ? env.kitmakerPublishTo : "both_devzone_pypi"

// GPU types that require open driver
REQUIRED_OPEN_DRIVER_TYPES = ["b100-ts2", "rtx-5080", "rtx-5090", "rtx-pro-6000", "rtx-pro-6000d"]

// GPU types that don't support dynamic driver flashing
REQUIRED_NO_DRIVER_TYPES = ["dgx-h100", "dgx-h200", "gh200", "gb10x"]

// Maximum SLURM infra-failure retries (total attempts = SLURM_INFRA_RETRY_MAX + 1).
// Recognised failure patterns are tagged with scope=SLURM or BOTH in the
// shared-lib PATTERN_CATALOG.
//
// Capped at 1 (2 attempts) because each SLURM attempt that times out at the
// partition walltime burns ~4 hours, and the dominant retryable failure
// (AgentOfflineException after test ran for hours) is a test-timeout
// proxy — not a transient blip worth multi-retry. Cross-layer total is also
// capped at 2: SLURM dispatcher pods pass singleAttempt:true to the outer
// K8s pod retry, so 1 pod × 2 SLURM attempts = 2 total.
SLURM_INFRA_RETRY_MAX = 1

// Only source-specific signatures are safe to match against arbitrary test
// stdout/stderr in the SLURM job log. Keep the concrete terms and their retry
// policy owned by FailureClassifier.
SLURM_JOB_LOG_EVIDENCE_QUERY_IDS = [
    "slurm-ucx-worker-address",
    "cuda-device-unavailable",
    "cuda-buffer-mapping",
    "nvidia-driver-unavailable",
    "gpu-lost",
    "gpu-ecc-uncorrectable",
    "nvlink-fabric-failure",
    "ffmpeg-apt-install-failed",
    "shared-fs-transport-shutdown",
    "flashinfer-cubin-download-network",
    "flashinfer-cubin-load-unverified",
]

PYTEST_TIMEOUT_EVIDENCE_QUERIES = [
    [id: "pytest-timeout", allOf: ["TRTLLM_PYTEST_TIMEOUT "]],
    [id: "pytest-timeout-attempt", allOf: ["TRTLLM_PYTEST_ATTEMPT "]],
]
PYTEST_TIMEOUT_EVIDENCE_LIMIT = 128

// Maximum K8s infra-failure retries (total attempts = K8S_INFRA_RETRY_MAX + 1).
// Kept distinct from SLURM_INFRA_RETRY_MAX so the two paths can be tuned
// independently as production telemetry comes in. Patterns tagged scope=K8S
// or BOTH in the shared-lib PATTERN_CATALOG.
//
// Capped at 1 (2 attempts) so a non-SLURM K8s stage runs at most 2 pods.
// For SLURM dispatcher pods this budget is bypassed (singleAttempt:true)
// to avoid nesting with the inner SLURM retry.
K8S_INFRA_RETRY_MAX = 1

// Infra-scoped fail-fast master switch. When true, a branch whose post-retry
// failure classifies as a positive infra abort (via
// FailureClassifier.isDeferrableInfra) is recorded and swallowed -- its sibling
// branches keep running instead of being SIGTERMed by failFast -- and a sub-job
// that saw only infra aborts (no genuine failure) resolves to UNSTABLE. When
// false, every failure rethrows and the original bare-boolean fail-fast is fully
// restored. Kept separate from params.enableFailFast so the scoped behavior can
// be disabled pipeline-wide without turning fail-fast itself off. Both K8s-scoped
// and SLURM-scoped aborts are deferred: runBranchesWithInfraDefer classifies each
// branch under its real execution scope (SLURM dispatcher stages under both K8S
// and SLURM, every other stage under K8S).
//
// Overridable without a code change by setting the ENABLE_INFRA_SCOPED_FAILFAST
// env var on the job. Env values are strings ("false" is truthy in Groovy), so
// the override goes through toBoolean() rather than the bare elvis.
ENABLE_INFRA_SCOPED_FAILFAST = env.ENABLE_INFRA_SCOPED_FAILFAST ? env.ENABLE_INFRA_SCOPED_FAILFAST.toBoolean() : true

// Per-stage override of the above: set `infraRetryMax` in a stage's opts map (the
// 3rd element of its parallel-jobs config tuple, alongside singleAttempt) to cap
// or disable stage-level infra retries for resource-scarce hardware pools --
// `infraRetryMax: 0` disables retries entirely (1 attempt). It may only reduce the
// budget: values above the scope global are clamped down to it (resolveInfraRetryMax),
// so it can never increase retries past these caps. It applies to whichever
// stage-level retry the stage uses: the SLURM retry (runLLMTestlistOnSlurm) for
// dispatcher pods, or the K8s pod retry (runKubernetesPodWithInfraRetry) for regular
// test pods. It does NOT touch the dispatcher-pod launch-retry (relaunching a cheap
// Blossom pod doesn't tax the scarce hardware). Null/absent = use the globals above.

// Fallback discriminator for SLURM timeouts.
// If we can't reach the SLURM node for an authoritative reason,
// we apply a heuristic: if the job needed more than this of its budget
// to fail, we treat it as a timeout.
SLURM_TIMEOUT_RETRY_FRACTION = 0.9

// SLURM states in which the job is still alive (no terminal verdict yet). When a
// monitor/agent exception surfaces while the job is in one of these, the failure
// is a transient infra blip (lost SSH/agent) -- not a test result -- so the stage
// should retry rather than defer an opaque exception to the classifier (which
// could mistake it for a test failure and not retry). Mirrors the active-state
// set the sbatch resubmit guard reuses an existing job on.
SLURM_NON_TERMINAL_STATES = [
    "RUNNING", "PENDING", "CONFIGURING", "COMPLETING",
    "REQUEUED", "RESIZING", "SUSPENDED", "SIGNALING", "STOPPED",
]

// How often the checkpoint watcher (jenkins/scripts/progress_upload_watcher.sh)
// snapshots the in-progress ${stageName}/ directory (containing the
// PeriodicJUnitXML reporter's results.xml) up to Artifactory. 10 minutes
// balances Artifactory traffic against staleness for multi-hour test stages.
PROGRESS_UPLOAD_INTERVAL_SEC = 600

// Typed-exception hierarchy and FailureClassifier (PATTERN_CATALOG, classify(),
// flattenThrowable) live in trtllm-jenkins-shared-lib under src/trtllm/. They
// were originally inline here, but the Jenkins script-security sandbox
// requires per-instance signature approval for `RuntimeException(String,
// Throwable)` and `Throwable.getSuppressed()` when those operations execute
// inside an inline pipeline script. Code under src/ in a shared library runs
// outside the sandbox, so the same operations work without approval.
//
// See trtllm-jenkins-shared-lib for the implementation; the imports at the
// top of this file pull them in.

// ENABLE_NGC_DEVEL_IMAGE_TEST is currently disabled in the Jenkins BuildDockerImageSanityTest job config
ENABLE_NGC_DEVEL_IMAGE_TEST = params.enableNgcDevelImageTest ?: false
ENABLE_NGC_RELEASE_IMAGE_TEST = params.enableNgcReleaseImageTest ?: false

COMMON_SSH_OPTIONS = Utils.DEFAULT_CUSTOM_SSH_OPTIONS

// Per-stage CBTS coverage exclusions applied on top of the upstream eligibility decision.
CBTS_EXCLUDE_STAGES = [] as Set

def isInfraDryRun() {
    return testFilter[(INFRA_DRY_RUN)] ?: false
}

def getShortenedJenkinsInstanceName() {
    return trtllm_utils.getShortenedInstanceName(env.JENKINS_URL ?: Jenkins.instance.rootUrl)
}

// A ModelExpress stage runs the donor/receiver tests with Redis and a ModelExpress server: as
// pod sidecars on Kubernetes, and as job steps on Slurm, which only the sbatch runner starts.
def isModelExpressStage(String stageName) {
    return stageName.contains("-ModelExpress-")
}

def isCbtsStage(String stageName) {
    // The pipeline-level kill switch is propagated by L0_MergeRequest.groovy.
    if (!(testFilter[(CBTS_COVERAGE)] ?: false)) {
        return false
    }
    // Skip performance measurements and keep functional-only disaggregated tests eligible.
    if (stageName.contains("Perf") && !stageName.contains("-Disagg-PerfSanity-FUNCTIONAL-ONLY-")) {
        return false
    }
    if (stageName.contains("-Ray-")) {
        return false
    }
    // Skip stages with no product Python coverage: TensorRT (legacy) and CPP (gtest).
    if (stageName.contains("TensorRT") || stageName.contains("CPP")) {
        return false
    }
    return !CBTS_EXCLUDE_STAGES.contains(stageName)
}

def freezeCbtsCoverage(String stageDir) {
    // pytest_sessionfinish already waited for every subscriber to save and leave, so this only
    // settles the directory against a writer CBTS never knew about.
    sh(
        returnStatus: true,
        script: """
            mkdir -p ${stageDir}
            prev=\$(stat -c %y ${stageDir} 2>/dev/null || echo unknown)
            for i in \$(seq 1 15); do
                sleep 1
                cur=\$(stat -c %y ${stageDir} 2>/dev/null || echo unknown)
                [ "\$cur" = "\$prev" ] && break
                prev=\$cur
            done
        """
    )
}

def scpFromRemoteCmd(Map remote, String remotePath, String localPath) {
    String portOpt = remote.port ? "-P ${remote.port} " : ""
    if (remote.privateKeyPath) {
        return "scp -i ${remote.privateKeyPath} ${portOpt}-r -p ${COMMON_SSH_OPTIONS} ${remote.user}@${remote.host}:${remotePath} ${localPath}"
    }
    return "sshpass -p '${remote.passwd}' scp ${portOpt}-r -p ${COMMON_SSH_OPTIONS} ${remote.user}@${remote.host}:${remotePath} ${localPath}"
}

// Return-status failures need an explicit retry loop; only publish validated archives.
def pullCbtsCoverageArchive(pipeline, Map remote, String remoteArchive, String localArchive, String stageName) {
    def gotArchive = false
    for (int attempt = 1; attempt <= 3 && !gotArchive; attempt++) {
        def partial = "${localArchive}.partial"
        sh "rm -f '${partial}'"
        def transferStatus = Utils.exec(
            pipeline,
            script: scpFromRemoteCmd(remote, remoteArchive, partial),
            returnStatus: true,
            numRetries: 1,
        )
        gotArchive = transferStatus == 0 && sh(
            returnStatus: true,
            script: "tar tzf '${partial}' >/dev/null && " +
                "mv '${partial}' '${localArchive}'",
        ) == 0
        if (!gotArchive && attempt < 3) {
            echo "CBTS: coverage transfer attempt ${attempt} failed for ${stageName}; retrying."
            sleep(time: 5 * attempt, unit: 'SECONDS')
        }
    }
    return gotArchive
}

// Print the last `lines` lines of the remote Slurm job log file to the console when the Slurm job fails.
// If the log file does not exist, print a message to the console.
def echoRemoteLogTail(def pipeline, Map remote, String remotePath, int lines = 200) {
    pipeline.echo("===== Last ${lines} lines of ${remotePath} on ${remote.host} =====")
    try {
        def tailOut = LocalTimeout.convert("tail of the remote log") { Utils.exec(
            pipeline,
            script: Utils.sshUserCmd(remote,
                "\"bash -c 'if [ -f \\\"${remotePath}\\\" ]; then tail -n ${lines} -- \\\"${remotePath}\\\"; " +
                "else echo \\\"[log not found: ${remotePath}]\\\"; fi'\""),
            returnStdout: true,
            numRetries: 1,
        ) }?.trim()
        pipeline.echo(tailOut ?: "")
    } catch (InterruptedException e) {
        throw e
    } catch (Exception tailEx) {
        if (trtllm_utils.hasAgentOfflineFailure(tailEx)) throw tailEx
        pipeline.echo("Ignorable warning: could not tail ${remotePath} on ${remote.host}: ${tailEx.message}")
    }
}

// Stream-scan the complete remote job log for the source-safe catalog subset,
// returning at most one occurrence of each signature. Matching policy and
// query precedence remain in the shared libraries.
def collectSlurmJobLogEvidence(def pipeline, Map remote, String remoteLogPath) {
    def queries = FailureClassifier.failureEvidenceQueries(InfraFailure.SLURM).findAll {
        SLURM_JOB_LOG_EVIDENCE_QUERY_IDS.contains(it.id)
    }
    def queryTerms = queries.collectMany { it.anyOf ?: (it.allOf ?: []) }.unique()
    if (!queryTerms) return [source: "SLURM_JOB_LOG", collectionStatus: "NO_MATCH"]
    def grepPatterns = queryTerms.collect {
        "-e '" + it.replace("'", "'\"'\"'") + "'"
    }.join(" ")
    try {
        def scanLog = "if [ -f '${remoteLogPath}' ]; then " +
            "grep -aFi ${grepPatterns} -- '${remoteLogPath}' 2>/dev/null " +
            '''| awk 'index($0, ".py::") == 0' ''' +
            "| grep -aFio ${grepPatterns} " +
            '''| awk '{ key=tolower($0); if (seen[key]++ == 0) print }'; fi'''
        def candidateText = Utils.exec(
            pipeline,
            script: "timeout 300s " + Utils.sshUserCmd(remote, Utils.bashWrappedRemoteCmd(scanLog)),
            returnStdout: true,
            retryOnFail: false,
            noNVDFEvent: true,
            timeout: false,
        )?.trim()
        def match = FailureEvidenceCollector.matchQueries(candidateText, queries)
        return [
            source: "SLURM_JOB_LOG",
            collectionStatus: match.matchedQueryId == null ? "NO_MATCH" : "MATCHED",
            matchedQueryId: match.matchedQueryId,
            matchedTerms: match.matchedTerms,
            matchedMessage: match.matchedMessage,
        ]
    } catch (InterruptedException interruptedError) {
        throw interruptedError
    } catch (Exception collectionError) {
        pipeline.echo("Ignorable warning: could not collect failure evidence from ${remoteLogPath} on " +
            "${remote.host}: ${collectionError.message}")
        return [source: "SLURM_JOB_LOG", collectionStatus: "COLLECTION_ERROR"]
    }
}

def timeoutEvidenceFile(String stageName) {
    String safeStageName = stageName.replaceAll(/[^A-Za-z0-9_.-]/, "_")
    String workspaceTmp = env.WORKSPACE_TMP ?: "${WORKSPACE}@tmp"
    // Keep transient evidence outside the stage directory so result archives
    // cannot include it. The start-of-stage cleanup remains authoritative if
    // an interruption prevents the best-effort final cleanup from running.
    return "${workspaceTmp}/pytest-timeout-evidence-${safeStageName}.txt"
}

def clearTimeoutEvidence(String stageName) {
    try {
        sh "rm -f '${timeoutEvidenceFile(stageName)}' || true"
        // Created by the agent so it stays the owner; the pytest plugin only appends to it.
        writeFile(file: timeoutEvidenceFile(stageName), text: "")
    } catch (InterruptedException interruptedError) {
        throw interruptedError
    } catch (Exception cleanupError) {
        echo "Ignorable warning: could not remove timeout evidence for ${stageName}: ${cleanupError.message}"
    }
}

def retainUnfinishedTimeoutEvidence(String stageName, String llmSrc) {
    String evidenceFile = timeoutEvidenceFile(stageName)
    if (!fileExists(evidenceFile)) {
        return
    }

    String unfinishedTestFile = "${WORKSPACE}/${stageName}/unfinished_test.txt"
    String helper = "${llmSrc}/jenkins/scripts/pytest_timeout_evidence.py"
    try {
        sh(
            script: "python3 '${helper}' --evidence-file '${evidenceFile}' " +
                "--unfinished-test-file '${unfinishedTestFile}'",
        )
    } catch (InterruptedException interruptedError) {
        throw interruptedError
    } catch (hudson.AbortException scopeError) {
        boolean ignorable =
            (scopeError.message ==~ /script returned exit code -?\d+/) &&
            FailureClassifier.flattenThrowable(scopeError).size() == 1 &&
            (FailureClassifier.classify(scopeError, InfraFailure.K8S) instanceof UserFailure)
        if (!ignorable) {
            throw scopeError
        }
        echo "Ignorable warning: could not scope timeout evidence before rerunning ${stageName}: ${scopeError.message}"
        return
    }
}

def recordTimeoutEvidenceLines(String stageName, Map evidence) {
    if (evidence?.collectionStatus != "MATCHED") {
        if (evidence?.collectionStatus == "COLLECTION_ERROR") {
            echo "Ignorable warning: timeout evidence collection failed for ${stageName}"
        }
        return
    }

    List<String> matchedLines = evidence.matches
        .collect { Map match -> match.matchedMessage?.toString()?.trim() }
        .findAll { it }
    if (matchedLines.isEmpty()) {
        return
    }

    String outputFile = timeoutEvidenceFile(stageName)
    List<String> existing = fileExists(outputFile) ? readFile(outputFile).readLines() : []
    List<String> merged = (existing + matchedLines).findAll { it?.trim() }.collect { it.trim() }.unique()
    writeFile(file: outputFile, text: merged.join("\n") + "\n")
    echo "Recorded ${matchedLines.size()} pytest timeout record(s) for ${stageName} from ${evidence.source}"
}

def collectOriginatingStepTimeoutEvidence(def pipeline, Throwable error, String stageName) {
    try {
        Map evidence = FailureEvidenceCollector.collectOriginatingStepMatchingLines(
            pipeline, error, PYTEST_TIMEOUT_EVIDENCE_QUERIES, PYTEST_TIMEOUT_EVIDENCE_LIMIT)
        recordTimeoutEvidenceLines(stageName, evidence)
    } catch (InterruptedException interruptedError) {
        throw interruptedError
    } catch (Exception collectionError) {
        echo "Ignorable warning: could not collect timeout evidence for ${stageName}: " +
            collectionError.message
    }
}

def collectSlurmTimeoutEvidence(def pipeline, Map remote, String remoteLogPath, String stageName) {
    try {
        def grepPatterns = PYTEST_TIMEOUT_EVIDENCE_QUERIES.collectMany {
            (it.allOf ?: []) + (it.anyOf ?: [])
        }.unique().collect {
            "-e '" + it.replace("'", "'\"'\"'") + "'"
        }.join(" ")
        String scanLog = "if [ -f '${remoteLogPath}' ]; then " +
            "grep -aF -m ${PYTEST_TIMEOUT_EVIDENCE_LIMIT} ${grepPatterns} " +
            "-- '${remoteLogPath}' 2>/dev/null || true; fi"
        String candidateText = Utils.exec(
            pipeline,
            script: Utils.sshUserCmd(remote, Utils.bashWrappedRemoteCmd(scanLog)),
            returnStdout: true,
            retryOnFail: false,
            noNVDFEvent: true,
        ) ?: ""
        List<Map<String, Object>> matches = FailureEvidenceCollector.matchQueryLines(
            candidateText, PYTEST_TIMEOUT_EVIDENCE_QUERIES, PYTEST_TIMEOUT_EVIDENCE_LIMIT)
        Map evidence = [
            source: "SLURM_JOB_LOG",
            collectionStatus: matches.isEmpty() ? "NO_MATCH" : "MATCHED",
            matches: matches,
        ]
        recordTimeoutEvidenceLines(stageName, evidence)
    } catch (InterruptedException interruptedError) {
        throw interruptedError
    } catch (Exception collectionError) {
        echo "Ignorable warning: could not collect timeout evidence from ${remoteLogPath} on " +
            "${remote.host}: ${collectionError.message}"
    }
}

// A successful SLURM verdict stands only on the results its final copy brought back: a
// results.xml left by a progress snapshot may be partial. Empty CBTS shards emit
// results-cbts-empty.xml instead of results.xml.
def requireFinalSlurmResults(String stageName, String finalXmlMarker) {
    def hasResults = (fileExists("${stageName}/results.xml") && readFile("${stageName}/results.xml").trim()) ||
        (fileExists("${stageName}/results-cbts-empty.xml") && readFile("${stageName}/results-cbts-empty.xml").trim())
    if (!fileExists(finalXmlMarker) || !hasResults) {
        throw new InfraFailure("The final test results of ${stageName} were not copied back; refusing to report success.",
            null, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-final-results-missing>")
    }
}

def uploadPhaseTimeline(String llmSrc, String timelineFile, String stageName, String executionMode, String postTag = "", List extraEnv = []) {
    if (!llmSrc || !timelineFile) {
        return
    }
    try {
        withEnv(extraEnv + [
            "PHASE_TIMELINE_SCRIPT=${llmSrc}/jenkins/scripts/phase_timeline.py",
            "PHASE_TIMELINE_FILE=${timelineFile}",
            "PHASE_TIMELINE_STAGE_NAME=${stageName ?: ''}",
            "PHASE_TIMELINE_EXECUTION_MODE=${executionMode ?: ''}",
            "PHASE_TIMELINE_ATTEMPT_TAG=${postTag ?: ''}",
        ]) {
            sh(label: "Upload phase timeline", script: '[ -f "$PHASE_TIMELINE_FILE" ] && [ -f "$PHASE_TIMELINE_SCRIPT" ] && timeout 60 python3 "$PHASE_TIMELINE_SCRIPT" upload || true')
        }
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "[PhaseTimeline] ${stageName}: upload skipped (${e.message})"
    }
}

// `postTag` uniquifies the uploaded tar filename, the Artifactory guard key and
// the locally-staged result XMLs when the same stageName is uploaded more than
// once in a build (e.g. SLURM infra-failure retries). First attempt passes "".
def uploadResults(def pipeline, SlurmCluster cluster, String clusterName, String nodeName, String stageName, String postTag="", boolean suppressTestReporting=false) {
    boolean localResultDirectoryMissing = false
    pipeline.stage('Submit Test Result') {
        sh "ls -al ${stageName}/ || true"
        if (!fileExists(stageName)) {
            echo "No local test-result directory for ${stageName}; skipping upload."
            localResultDirectoryMissing = true
            return
        }

        if (suppressTestReporting) {
            // This attempt is superseded by a planned retry. Rename its XMLs so
            // Collect Test Result does not ingest them after extracting the tar.
            // The progress snapshot still contains the old names, so it must not
            // be promoted and the modified directory must be uploaded instead.
            sh """
                cd ${stageName} && for f in results*.xml; do
                    [ -e "\$f" ] && mv "\$f" "superseded-\$f"
                done || true
            """
        }

        // Collect coverage before packaging results.
        if (isCbtsStage(stageName)) {
            boolean interruptionWasActualInsideTimeout = false
            try {
                timeout(time: 5, unit: 'MINUTES') {
                    try {
                        CloudManager.withSlurmSshCredentials(pipeline, clusterName, cluster) { remote ->
                            def remoteWs = "/home/svc_tensorrt/bloom/scripts/${nodeName}"
                            def cbtsLocalDir = "${stageName}/cbts${postTag}"
                            def cbtsArchive = "cbts_coverage_${stageName}.tar.gz"
                            sh "mkdir -p ${cbtsLocalDir}"
                            def archiveScript = "cd '${remoteWs}' && { sleep 2; " +
                                "if tar czf '${cbtsArchive}' .cbtscov.${stageName}*.sqlite; then " +
                                "tar tzf '${cbtsArchive}' >/dev/null; else rm -f '${cbtsArchive}'; exit 1; fi; }"
                            def archiveScriptB64 = archiveScript.bytes.encodeBase64().toString()
                            def archiveStatus = Utils.exec(
                                pipeline,
                                script: Utils.sshUserCmd(remote, "\"echo ${archiveScriptB64} | base64 -d | bash\""),
                                returnStatus: true,
                                numRetries: 3,
                            )
                            if (archiveStatus != 0) {
                                echo "CBTS: no coverage archive created for ${stageName} (remote status ${archiveStatus})."
                            } else {
                                def gotArchive = pullCbtsCoverageArchive(
                                    pipeline, remote, "${remoteWs}/${cbtsArchive}",
                                    "${cbtsLocalDir}/${cbtsArchive}", stageName)
                                if (gotArchive) {
                                    // Aggregation flattens directories; tag retry filenames too.
                                    def coverageTransformOpt = postTag ? "--transform 's|[.]sqlite\$|${postTag}.sqlite|'" : ""
                                    sh "tar xzf ${cbtsLocalDir}/${cbtsArchive} ${coverageTransformOpt} -C ${cbtsLocalDir}/ && rm -f ${cbtsLocalDir}/${cbtsArchive}"
                                } else {
                                    echo "CBTS: coverage archive transfer failed for ${stageName}."
                                }
                            }
                        }
                    } catch (FlowInterruptedException e) {
                        interruptionWasActualInsideTimeout = e.isActualInterruption()
                        throw e
                    }
                }
            } catch (FlowInterruptedException e) {
                // Jenkins marks this timeout non-actual only after leaving its own block.
                if (interruptionWasActualInsideTimeout && !e.isActualInterruption() &&
                    e.causes && e.causes.every { it.class.simpleName == 'ExceededTimeout' }) {
                    echo "CBTS: coverage pull for ${stageName} timed out; continuing."
                } else {
                    throw e
                }
            } catch (InterruptedException e) {
                throw e
            } catch (Exception e) {
                echo "CBTS: coverage pull for ${stageName} skipped (${e.message}); continuing."
            }
        }

        // Archive current results, tagging XML members without renaming local files.
        ensureStageResultNotUploaded("${stageName}${postTag}")
        def transformOpt = postTag ? "--transform 's|^\\(${stageName}/results[^/]*\\)\\.xml\$|\\1${postTag}.xml|'" : ""
        sh "tar -czvf results-${stageName}${postTag}.tar.gz ${transformOpt} ${stageName}/"
        uploadTestResult("results-${stageName}${postTag}.tar.gz", "test-results")
        deleteProgressArtifact(pipeline, stageName, postTag)
    }

    if (localResultDirectoryMissing) {
        return
    }

    // For a reportable attempt, rename local results*.xml with postTag so
    // junit() reports each attempt separately. Superseded attempts were already
    // renamed above and therefore do not match this loop.
    if (postTag) {
        sh """
            cd ${stageName}
            for f in results*.xml; do
                [ -f "\$f" ] || continue
                case "\$f" in *${postTag}.xml) continue ;; esac
                mv "\$f" "\${f%.xml}${postTag}.xml" || true
            done
        """
    }

    // junit() uses local XML files already downloaded by the final progress snapshot.
    def hasLocalResults = sh(script: "ls ${stageName}/results*.xml 2>/dev/null | wc -l", returnStdout: true).trim().toInteger() > 0
    if (hasLocalResults && !suppressTestReporting) {
        junit(allowEmptyResults: true, testResults: "${stageName}/results*.xml", keepProperties: true)
    } else if (suppressTestReporting) {
        echo "[INFRA-RETRY] ${stageName}${postTag}: suppressing junit() because a retry is still planned"
    }
}

def getInfraDryRunPytestTargets(testListPath) {
    if (!isInfraDryRun()) {
        return []
    }

    // --test-list filters after collection, so also pass the exact rendered
    // nodeid positionally to avoid importing unrelated product tests.
    def targets = readFile(file: testListPath).readLines()
        .collect { it.trim().split(/\s+/, 2)[0] }
        .findAll { it.contains("::") }
    def expectedTarget =
        "test_infra_dry_run_benchmark.py::test_infra_dry_run_benchmark"
    if (targets != [expectedTarget]) {
        error "Unexpected pytest targets in infrastructure dry-run list ${testListPath}: ${targets}"
    }
    return targets
}

// SLURM job IDs are digit-only. Not String.isNumber(): that is a
// BigDecimal-style parse, so values like "1.5" pass and later feed
// invalid IDs into scancel/sacct/scontrol.
def isValidSlurmJobId(def slurmJobID) {
    return slurmJobID && slurmJobID.toString() ==~ /\d+/
}

// Named after what the fat sqsh bakes in: the commit, the base image, the package
// (which also tells x86 from SBSA) and the builder script.
// Every pipeline that tests the same commit therefore reuses one file.
// Computed only here; the builder and prepare_container.sh receive it as FAT_SQSH_PATH.
def computeFatSqshPath(String fatSqshDir, String llmTarArtifactPath, String fatBuildScriptLocalPath) {
    def shortHash = { String text -> sh(returnStdout: true, script: "printf '%s' '${text}' | sha256sum | cut -c1-8").trim() }
    // The commit the package was built from: L0_MergeRequest passes gitlabCommit with the artifactPath
    // it built, and artifactCommit overrides it when testing another commit's artifacts (as linuxPkgName).
    def commit = env.artifactCommit ?: env.gitlabCommit
    // Without a commit, fall back to the artifact path, which is unique per pipeline.
    def commitTag = commit ? commit.take(8) : shortHash(llmTarArtifactPath)
    def imageTag = LLM_DOCKER_IMAGE.contains("@sha256:") ? LLM_DOCKER_IMAGE.split("@sha256:")[1].take(8) : shortHash(LLM_DOCKER_IMAGE)
    // Pre-merge tests the canonical package and post-merge tests bolted-<package>; both
    // are the commit's build for that arch, so the BOLT prefix is not part of the name.
    def packageTag = llmTarArtifactPath.tokenize('/')[-1]
        .replaceAll(/^bolted-/, '').replaceAll(/\.tar\.gz$/, '').replaceAll(/[^A-Za-z0-9._-]/, '_')
    def scriptHash = sh(returnStdout: true, script: "sha256sum ${fatBuildScriptLocalPath} | cut -c1-8").trim()
    def name = "fat-commit-${commitTag}-image-${imageTag}-${packageTag}-script-${scriptHash}"
    return [name: name, path: "${fatSqshDir}/${name}.sqsh"]
}

def escapeShellDoubleQuoted(def value) {
    return (value?.toString() ?: '')
        .replace('\\', '\\\\')    // Backslash
        .replace('"', '\\"')      // Double quote
        .replace('$', '\\$')      // Dollar sign (prevent variable expansion)
        .replace('`', '\\`')      // Backtick (prevent command substitution)
}

// Shared by the SLURM agent and sbatch flows.
def generateFatBuildSbatchScript(Map args) {
    def pipIndexUrl = escapeShellDoubleQuoted(args.pipIndexUrl)
    def pipIndexExport = pipIndexUrl ? "export PIP_INDEX_URL=\"${pipIndexUrl}\"\n" : ""
    return """\
#!/bin/bash
#SBATCH --output=${args.fatBuildLogPath}
#SBATCH ${args.fatBuilderArgs}
export FAT_CONTAINER_DIR="${args.containerDir}"
export FAT_CONTAINER="${args.container}"
export FAT_SQSH_PATH="${args.fatSqshPath}"
export FAT_LLM_TAR_ARTIFACT_PATH="${args.llmTarArtifactPath}"
export FAT_BUILD_SCRIPT_PATH="${args.fatBuildScriptPathNode}"
export FAT_TAR_NAME="${args.tarName}"
export FAT_FETCH_HELPER_PATH="${args.fetchHelperPathNode}"
export ARTIFACTORY_NETRC="${args.artifactoryNetrcPathNode}"
export ARTIFACTORY_CREDENTIAL_ID="${LLM_ARTIFACTS_CREDENTIALS_ID}"
${pipIndexExport}bash "${args.fatBuildBodyPathNode}"
""".stripIndent()
}

def generateFatPrepareScript(Map args) {
    return """\
#!/bin/bash
export FAT_SQSH_PATH="${args.fatSqshPath}"
export FAT_BUILD_SBATCH_PATH="${args.fatBuildSbatchPathNode}"
export FAT_BUILD_LOG_TEMPLATE="${args.fatBuildLogPath}"
export FAT_ARTIFACTORY_NETRC="${args.artifactoryNetrcPathNode}"
bash "${args.prepareBodyPathNode}"
""".stripIndent()
}

// Delivers the netrc with which the fat sqsh builder reads the packaged build. It is separate from
// the GPU job's netrc, which slurm_install.sh deletes after its own download while a builder that
// is still queued has yet to read the package. The builder deletes it once its download is done,
// and prepare_container.sh deletes it when this stage submits no builder.
def deliverFatBuilderNetrc(pipeline, def remote, String netrcPathNode) {
    def netrcPathLocal = "${pipeline.pwd(tmp: true)}/artifactory-netrc-${UUID.randomUUID().toString()}"
    try {
        trtllm_utils.writeArtifactoryNetrc(netrcPathLocal)
        // scp -p keeps the netrc's 600 mode on the node.
        Utils.copyFileToRemoteHost(pipeline, remote, netrcPathLocal, netrcPathNode)
    } finally {
        sh(label: "Remove Artifactory netrc", script: "rm -f '${netrcPathLocal}'")
    }
}

// Copies files into a Slurm job workspace on the frontend in one ssh round trip. Each entry is
//   [local: <path on this node>, remote: <path inside the workspace>, mode: "755" | "644" | "600",
//    atomic: <true to replace the file through a .tmp copy and a rename>,
//    label: <title under which the file is printed to the log>].
// The files are staged with their final modes under umask 077 and unpacked with tar -p, so a
// secret never exists on the frontend with a wider mode. The remote command has only words,
// single quotes and &&, which every login shell parses the same way.
def uploadToSlurmWorkspace(pipeline, def remote, String workspace, List files) {
    def stageDir = "${pipeline.pwd(tmp: true)}/slurm-upload-${UUID.randomUUID().toString()}"
    def scripts = slurmUploadScripts(stageDir, workspace, files)
    try {
        pipeline.sh(label: "Stage files for the Slurm job workspace", script: scripts.stage)
        LocalTimeout.convert("upload the SLURM workspace files") { Utils.exec(
            pipeline,
            script: "cat '${stageDir}.tar' | " + Utils.sshUserCmd(remote, "\"${scripts.unpack}\""),
            numRetries: 3
        ) }
    } finally {
        pipeline.sh(label: "Remove staged files", script: "rm -rf '${stageDir}' '${stageDir}.tar'")
    }
}

// The local staging script and the remote unpack command of uploadToSlurmWorkspace.
@NonCPS
def slurmUploadScripts(String stageDir, String workspace, List files) {
    def safePath = ~/[A-Za-z0-9._\/+-]+/
    if (!workspace.startsWith("/") || !(workspace ==~ safePath)) {
        throw new Exception("Unsafe Slurm job workspace: ${workspace}")
    }
    def lines = ["set -eu", "umask 077", "mkdir -p '${stageDir}'"]
    def members = [] as LinkedHashSet
    def renames = []
    files.each { file ->
        String local = file.local
        String remotePath = file.remote
        String mode = file.mode
        String label = file.label
        if (!(mode in ["755", "644", "600"])) {
            throw new Exception("Unsupported mode ${mode} for ${remotePath}")
        }
        if (!local || local.contains("'")) {
            throw new Exception("Unsafe local path for ${remotePath}: ${local}")
        }
        if (!remotePath?.startsWith("${workspace}/")) {
            throw new Exception("${remotePath} is outside ${workspace}")
        }
        String relative = remotePath.substring(workspace.length() + 1)
        if (!(relative ==~ safePath) || relative.split("/").any { it in ["", ".", ".."] }) {
            throw new Exception("Unsafe path in the Slurm job workspace: ${remotePath}")
        }
        String staged = file.atomic ? "${relative}.tmp" : relative
        lines << "install -D -m ${mode} '${local}' '${stageDir}/${staged}'"
        if (label) {
            if (mode == "600" || label.contains("'")) {
                throw new Exception("Refusing to print ${remotePath} under label ${label}")
            }
            lines << "echo '${label}:'"
            lines << "cat '${local}'"
        }
        members << staged.tokenize("/")[0]
        if (file.atomic) {
            renames << "mv -f '${workspace}/${relative}.tmp' '${workspace}/${relative}'"
        }
    }
    lines << "tar -C '${stageDir}' -cf '${stageDir}.tar' ${members.collect { "'${it}'" }.join(' ')}"
    lines << "tar -tvf '${stageDir}.tar'"
    def unpack = (["mkdir -p '${workspace}'", "tar -xpmf - -C '${workspace}'"] + renames).join(" && ")
    return [stage: lines.join("\n"), unpack: unpack]
}

// Starts the fat sqsh builder as soon as its files are on the frontend, so that the build overlaps
// the rest of Initialize Test and Prepare Container only waits for it. Returns the result that
// prepare_container.sh prints in submit-only mode (FAT_EARLY_SUBMIT_RESULT), or null when it did
// not run: the package's prepare_container.sh has no submit-only mode, or the step failed. Either
// way Prepare Container then submits the builder itself when it finds none.
def submitFatBuilderEarly(pipeline, def remote, String preparePathNode, String prepareBodyLocalPath) {
    if (!pipeline.readFile(prepareBodyLocalPath).contains("FAT_BUILD_SUBMIT_ONLY")) {
        echo "[Fat sqsh early submit] Skipped: this package's prepare_container.sh has no submit-only mode."
        return null
    }
    try {
        def output = Utils.exec(
            pipeline,
            script: "timeout 120 " + Utils.sshUserCmd(remote, "\"env FAT_BUILD_SUBMIT_ONLY=1 ${preparePathNode}\""),
            returnStdout: true,
            numRetries: 2
        )
        echo output
        return fatEarlySubmitResult(output)
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        // A dead frontend must reach the enclosing withSlurmFrontendFailover.
        if (CloudManager.isSlurmFrontendConnectionFailure(pipeline, e)) {
            throw e
        }
        echo "[Fat sqsh early submit] Failed: ${e.toString()}. Prepare Container submits the builder instead."
        return null
    }
}

@NonCPS
def fatEarlySubmitResult(String output) {
    def match = (output ?: "") =~ /FAT_EARLY_SUBMIT_RESULT=(\w+)/
    return match.find() ? match.group(1) : null
}

@NonCPS
def extractSacctMetaLine(String rawOutput, String slurmJobID) {
    if (!rawOutput || !slurmJobID) {
        return null
    }
    def prefix = "${slurmJobID}|"
    String matched = null
    for (String rawLine : rawOutput.readLines()) {
        def trimmed = rawLine.trim()
        if (trimmed.startsWith(prefix)) {
            matched = trimmed
        }
    }
    return matched
}

def emitSlurmJobMeta(def pipeline, def remote, def slurmJobID) {
    if (!isValidSlurmJobId(slurmJobID)) {
        return
    }
    def jobId = slurmJobID.toString().trim()
    def baseFields = "JobID,Cluster,Partition,NodeList,AllocNodes,AllocTRES,State,ExitCode,Reason,ElapsedRaw,Submit,Eligible,Start,End"
    def sacctEnv = "env TZ=UTC SLURM_TIME_FORMAT=standard"
    def sacctCmd = "${sacctEnv} sacct -j ${jobId} -X --parsable2 -n --format=${baseFields},FailedNode 2>/dev/null " +
        "|| ${sacctEnv} sacct -j ${jobId} -X --parsable2 -n --format=${baseFields} 2>/dev/null || true"
    try {
        def out = Utils.exec(
            pipeline,
            script: "timeout 30 " + Utils.sshUserCmd(remote, Utils.bashWrappedRemoteCmd(sacctCmd)),
            returnStdout: true,
            numRetries: 1,
        )
        def metaLine = extractSacctMetaLine(out?.toString(), jobId)
        if (metaLine) {
            pipeline.echo("[SLURM-META] v1 ${metaLine}")
        }
    } catch (FlowInterruptedException e) {
        throw e
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        pipeline.echo("Warning: could not emit SLURM metadata for job ${jobId}: ${e.message}")
    }
}

def cleanUpSlurmResources(def pipeline, SlurmCluster cluster, String clusterName, String jobUID){
    CloudManager.withSlurmFrontendFailover(pipeline, clusterName, cluster) { remote ->
        def jobWorkspace = "/home/svc_tensorrt/bloom/scripts/${jobUID}"
        def s3SpoolRoot = "/home/svc_tensorrt/bloom/scripts/.s3-spool-${jobUID}"

        Utils.exec(pipeline, script: "echo \"=== [Clean Up Slurm Resource] START: \$(date '+%Y-%m-%d %H:%M:%S') jobUID=${jobUID} ===\"")
        Utils.exec(pipeline, script: "echo Sleeping to allow Slurm job completion; sleep 30")

        def slurmJobID = LocalTimeout.convert("read the SLURM job id") { Utils.exec(
            pipeline,
            // Try to grab the job id from ${jobWorkspace}/slurm_job_id.txt.
            // The slurm_run.sh will add the slurm job id in that file.
            script: Utils.sshUserCmd(
                remote,
                "\"cat ${jobWorkspace}/slurm_job_id.txt || true\""
            ),
            returnStdout: true
        ) }.trim()

        if (!isValidSlurmJobId(slurmJobID)) {
            echo "Slurm job may not submit successfully. No job ID found."
        } else {
            Utils.exec(pipeline, script: "echo \"=== [Clean Up Slurm Resource] gpu_job_id=${slurmJobID} ===\"")

            LocalTimeout.convert("cancel the SLURM job") { Utils.exec(
                pipeline,
                script: Utils.sshUserCmd(
                    remote,
                    "\"scancel ${slurmJobID} || true; sacct -j ${slurmJobID} --format=JobID,JobName%100,Partition%15,Account%15,State,ExitCode,NodeList%30 || true; scontrol show job ${slurmJobID} || true\""
                )
            ) }
        }

        Utils.exec(pipeline, script: "echo Sleeping to allow Slurm job termination; sleep 30")
        emitSlurmJobMeta(pipeline, remote, slurmJobID)

        // A fat sqsh builder that this stage submitted must not start after the stage ends: it
        // would read the netrc and scripts deleted below. Its sbatch wrapper is the stage's own,
        // so its Command identifies it. A running builder is left to finish, since other stages
        // may be waiting for it. With --ctld the controller applies --state=PENDING when it handles
        // the request, so it skips a builder that has started since squeue listed it.
        def cancelQueuedFatBuilder = """\
            for id in \$(squeue -h -u "\$(id -un)" -t PENDING -o '%i %j' 2>/dev/null | awk '\$2 ~ /^fat_build_/ {print \$1}'); do
                command=\$(scontrol show job "\$id" 2>/dev/null | grep -oP '(?<=Command=)\\S+' || true)
                if [ "\$command" = '${jobWorkspace}/${jobUID}-fat_build_sbatch.sh' ]; then
                    echo "Cancelling fat sqsh builder \$id of ${jobUID} unless it has started"
                    scancel --ctld --state=PENDING "\$id" || true
                fi
            done
        """.stripIndent()
        Utils.exec(
            pipeline,
            script: Utils.sshUserCmd(remote, "\"echo ${cancelQueuedFatBuilder.bytes.encodeBase64().toString()} | base64 -d | bash\""),
            returnStatus: true,
            numRetries: 3,
        )

        def cleanupCommands = [
            // .sqsh is shared across jobs (named by image digest), so age-prune
            // instead of deleting per job; reused images keep a refreshed mtime.
            "find ${cluster.scratchPath}/users/svc_tensorrt/containers -maxdepth 1 -name 'container-*.sqsh' -mtime +10 -delete 2>/dev/null || true",
            "find ${cluster.scratchPath}/users/svc_tensorrt/containers -maxdepth 1 \\( -name 'container-*.tmp' -o -name 'container-*.lock' \\) -mtime +1 -delete 2>/dev/null || true",
            // Fat sqsh files are shared across jobs (keyed by commit, image, package and builder
            // script), so age-prune rather than delete per job; reused ones keep a refreshed mtime.
            "find ${cluster.scratchPath}/users/svc_tensorrt/fat_sqsh -maxdepth 1 -name 'fat-*.sqsh' -mtime +2 -delete 2>/dev/null || true",
            "find ${cluster.scratchPath}/users/svc_tensorrt/fat_sqsh -maxdepth 1 -name 'fat-*.sqsh.*.tmp' -mtime +1 -delete 2>/dev/null || true",
            // Keep the job workspace (job-output.log etc.) for debugging; the
            // PruneSlurmOutputs job in trt-llm-automation-tools (prune-slurm-outputs/)
            // removes it after the retention period and reads these paths, so keep both
            // in sync. Drop the S3 spool and anything holding credentials right away: the launch
            // script embeds HF/GitHub tokens and OpenSearch credentials, and the
            // netrc files hold the Artifactory credentials.
            "rm -rf ${s3SpoolRoot} ${jobWorkspace}/s3_secret_key ${jobWorkspace}/enroot-config ${jobWorkspace}/mx-enroot-config ${jobWorkspace}/${jobUID}-slurm_launch.sh ${jobWorkspace}/artifactory-netrc ${jobWorkspace}/fat-artifactory-netrc || true",
        ].join(" ; ")
        LocalTimeout.convert("clean up the SLURM workspace") { Utils.exec(
            pipeline,
            script: Utils.sshUserCmd(
                remote,
                Utils.bashWrappedRemoteCmd(cleanupCommands)
            )
        ) }

        Utils.exec(pipeline, script: "echo \"=== [Clean Up Slurm Resource] END: \$(date '+%Y-%m-%d %H:%M:%S') gpu_job_id=${slurmJobID} jobUID=${jobUID} cleaned up ===\"")
    }
}

// Methods to run Slurm job with Jenkins Agent
def cleanUpNodeResources(def pipeline, SlurmCluster cluster, String clusterName, String nodeName, String slurmJobID) {
    Utils.exec(pipeline, script: "echo Sleeping to allow docker stop; sleep 30")

    CloudManager.destroyNode(nodeName)

    Utils.exec(pipeline, script: "echo Sleeping to allow node destruction; sleep 30")

    CloudManager.withSlurmFrontendFailover(pipeline, clusterName, cluster) { remote ->
        // A missing/non-numeric ID means the job was never submitted (or its ID
        // never captured); running the dump anyway executes `scancel null` /
        // `scontrol show job null`, whose "Invalid job id specified" output then
        // shows up in failure analysis as a bogus error signature.
        if (!isValidSlurmJobId(slurmJobID)) {
            Utils.exec(pipeline, script: "echo \"No SLURM job ID captured for node ${nodeName}; skipping job cleanup dump\"")
        } else {
            Utils.exec(pipeline, script: "echo Slurm job ID: ${slurmJobID}")

            LocalTimeout.convert("cancel the SLURM job") { Utils.exec(
                pipeline,
                script: Utils.sshUserCmd(
                    remote,
                    "\"scancel ${slurmJobID} || true; sacct -j ${slurmJobID} --format=JobID,JobName%100,Partition%15,Account%15,State,ExitCode,NodeList%30 || true; scontrol show job ${slurmJobID} || true\""
                )
            ) }
        }

        Utils.exec(pipeline, script: "echo Sleeping to allow Slurm job termination; sleep 30")
        emitSlurmJobMeta(pipeline, remote, slurmJobID)

        def entrypoint = SlurmConfig.containerRuntimeToEntrypoint[cluster.containerRuntime]
        def cleanupCommands = [
            "rm -rf /home/svc_tensorrt/bloom/scripts/agent-${nodeName}.jar /home/svc_tensorrt/bloom/scripts/${nodeName}-${entrypoint} || true",
            "rm -rf ${cluster.scratchPath}/users/svc_tensorrt/enroot-config-${nodeName} || true",
            // The fat sqsh builder's netrc, in case neither the builder nor Prepare Container
            // removed it.
            "rm -f /home/svc_tensorrt/bloom/scripts/${nodeName}/fat-artifactory-netrc || true",
            // .sqsh is shared across jobs (named by image digest), so age-prune
            // instead of deleting per job; reused images keep a refreshed mtime.
            "find ${cluster.scratchPath}/users/svc_tensorrt/containers -maxdepth 1 -name 'container-*.sqsh' -mtime +10 -delete 2>/dev/null || true",
            "find ${cluster.scratchPath}/users/svc_tensorrt/containers -maxdepth 1 \\( -name 'container-*.tmp' -o -name 'container-*.lock' \\) -mtime +1 -delete 2>/dev/null || true",
            "find ${cluster.scratchPath}/users/svc_tensorrt/fat_sqsh -maxdepth 1 -name 'fat-*.sqsh' -mtime +2 -delete 2>/dev/null || true",
            "find ${cluster.scratchPath}/users/svc_tensorrt/fat_sqsh -maxdepth 1 -name 'fat-*.sqsh.*.tmp' -mtime +1 -delete 2>/dev/null || true",
        ].join(" ; ")
        LocalTimeout.convert("clean up the node workspace") { Utils.exec(
            pipeline,
            script: Utils.sshUserCmd(
                remote,
                Utils.bashWrappedRemoteCmd(cleanupCommands)
            )
        ) }

        Utils.exec(pipeline, script: "echo Slurm job ID: ${slurmJobID} cleaned up")
    }
}

// ---- Off-pod SLURM resource reconciliation --------------------------------
// A SLURM stage runs inside a K8s dispatcher pod that ssh-drives the job on the
// login node. If that pod dies mid-run (eviction, container error, agent
// offline), the in-pod cleanup can no longer reach the controller, so the SLURM
// job and any Jenkins agent node leak. State + reconciliation live in the shared
// `resourceLedger` (trtllm-jenkins-shared-lib). Each SLURM stage registers
// sibling entries -- "<stage>/dispatcher-pod" (the pod spec, from the pod
// wrapper) and one "<stage>/slurm/<job UID or node name>" per attempt (that
// attempt's SLURM job / Jenkins node, from the stage body) -- so freeing the
// job/node after a successful in-pod cleanup (markReclaimed) never disturbs the
// pod spec a *later* attempt's off-pod reconciliation needs, and an attempt
// whose cleanup failed stays registered beside the next one. The ledger stores
// only serializable primitives (it rejects anything else) so pipeline
// persistence is unaffected; the SlurmCluster is rebuilt from clusterName at
// reconcile time. The functions below are thin SLURM-specific adapters over
// that generic ledger.
//
// Shared-library contract used below (trtllm-jenkins-shared-lib), documented here
// for equivalence with the pre-shared inlined finalizer this replaced:
//   * ContextDeath.isContextDeath(e) -- true when the flattened cause + suppressed
//     chain contains a dispatcher-pod-death signal: "pod failed (reason:", "pod
//     just failed", "pod failed because container terminated", "unable to create
//     live filepath". Same pattern set the inlined isDispatcherPodFailure matched,
//     now also traversing suppressed exceptions' own cause chains.
//   * register(id, type, fields, ownerBuildTag) -- merges non-null fields into the
//     id's entry; stores serializable primitives only (rejects anything else); a
//     `fields` map may not overwrite the reserved id/type/ownerBuildTag keys.
//   * markReclaimed(id) -- drops the entry (idempotent).
//   * get(id) -- a deep-copied snapshot of the entry, or null.
//   * reconcile(pipeline, select, reclaim) -- for each live entry matching
//     select(entry), runs reclaim(pipeline, entry): deregisters entries whose
//     reclaim returns truthy; leaves live those returning falsy or throwing (a
//     throw is logged, never propagated). This is the equivalence backbone --
//     "reconcile off-pod, deregister on success, leave for the sweep on failure."

// Register a live SLURM resource. The pod wrapper passes a podSpec (recorded
// under "<stage>/dispatcher-pod"); the stage body passes the SLURM job / Jenkins
// node identity (recorded under "<stage>/slurm/<jobUID or nodeName>", one entry
// per attempt). Keyed separately so they are reclaimed independently. Absent
// fields are skipped by the ledger.
void registerSlurmResource(String stageName, Map fields) {
    if (!stageName) {
        return
    }
    if (fields.containsKey('podSpec')) {
        resourceLedger.register(id: "${stageName}/dispatcher-pod", type: 'k8sDispatcherPod',
            fields: [podSpec: fields.podSpec, containerName: fields.containerName],
            ownerBuildTag: env.BUILD_TAG)
    } else {
        resourceLedger.register(id: "${stageName}/slurm/${fields.jobUID ?: fields.nodeName}",
            type: fields.usedSbatch ? 'slurmJob' : 'slurmNode',
            fields: [clusterName: fields.clusterName, nodeName: fields.nodeName,
                     jobUID: fields.jobUID, slurmJobId: fields.slurmJobId, usedSbatch: fields.usedSbatch],
            ownerBuildTag: env.BUILD_TAG)
    }
}

// Called once an attempt's resources are actually torn down: drop that attempt's
// SLURM job/node entry (`attempt` is its jobUID or nodeName). The stage's
// dispatcher-pod entry is a separate id and is left intact (a later attempt's
// off-pod reconciliation still needs its pod spec).
void deregisterSlurmResource(String stageName, String attempt) {
    if (!stageName) {
        return
    }
    resourceLedger.markReclaimed("${stageName}/slurm/${attempt}")
}

// Reclaim one orphaned SLURM entry off the (dead) dispatcher pod: launch a fresh
// short-lived pod and run the normal cleanup from there (scancel the job, clean
// the workspace, and -- agent path -- drop the leaked Jenkins node). Returns true
// when the entry is reconciled (so resourceLedger deregisters it) and false when
// it cannot be (left for the post-build sweep / manual cleanup). The pod spec and
// container come from the sibling "<stage>/dispatcher-pod" entry; an in-catch
// caller may pass podSpecOverride to use the failing attempt's spec directly.
// Best-effort: a launch/cleanup failure is logged and the entry left live; it
// never masks the stage's own failure. Used as the reclaim body for both the
// in-catch finalize and the post-build sweep.
def reconcileSlurmResource(pipeline, def entry, def podSpecOverride = null) {
    // The ledger is shared build-wide; only SLURM job/node entries are
    // reconcilable here. Never touch (or deregister) another subsystem's entry a
    // selector might pass in -- return false to leave it live and untouched.
    if (entry.type != 'slurmJob' && entry.type != 'slurmNode') {
        return false
    }
    // Pod died before any job/node was provisioned: nothing to reconcile.
    if (!entry.jobUID && !entry.nodeName) {
        return true
    }
    def podEntry = resourceLedger.get(((entry.id ?: "") as String).replaceFirst(/\/slurm\/[^\/]+$/, "/dispatcher-pod"))
    def podSpec = podSpecOverride ?: podEntry?.podSpec
    def containerName = podEntry?.containerName ?: "trt-llm"
    def cluster = entry.clusterName ? SlurmConfig.clusterConfig[entry.clusterName] : null
    if (!podSpec || !cluster) {
        echo "[SLURM-FINALIZER] ${entry.id}: cannot reconcile off-pod (missing pod spec or unknown cluster " +
             "'${entry.clusterName}'); SLURM job=${entry.slurmJobId ?: entry.jobUID ?: 'unknown'} " +
             "node=${entry.nodeName ?: 'n/a'} may need manual cleanup."
        return false
    }
    try {
        echo "[SLURM-FINALIZER] ${entry.id}: reconciling orphaned SLURM resources off-pod " +
             "(job=${entry.slurmJobId ?: entry.jobUID}, node=${entry.nodeName ?: 'n/a'})."
        def stageName = entry.id.toString().replaceFirst(/\/slurm\/[^\/]+$/, "")
        launchKubernetesStagePod(pipeline, podSpec, containerName, stageName, [reportFailure: false], {
            if (entry.usedSbatch) {
                cleanUpSlurmResources(pipeline, cluster, entry.clusterName, entry.jobUID)
            } else {
                cleanUpNodeResources(pipeline, cluster, entry.clusterName, entry.nodeName, entry.slurmJobId)
            }
        })
        echo "[SLURM-FINALIZER] ${entry.id}: off-pod reconciliation complete."
        return true
    } catch (Exception e) {
        echo "[SLURM-FINALIZER] ${entry.id}: off-pod reconciliation failed (${e.toString()}); leaving entry for post-build sweep."
        return false
    }
}

// Reconcile this stage's orphaned SLURM jobs/nodes off-pod, every attempt's (in-catch,
// on a detected dispatcher-pod death). podSpecOverride is the failing attempt's pod
// spec so reconciliation never depends on the sibling entry surviving.
def finalizeOrphanedSlurmResource(pipeline, String stageName, def podSpecOverride = null) {
    if (!stageName) {
        return
    }
    resourceLedger.reconcile(pipeline,
        { (it.id as String).startsWith("${stageName}/slurm/") },
        { p, entry -> reconcileSlurmResource(p, entry, podSpecOverride) })
}

// Post-build backstop: reconcile any SLURM job/node still registered at the end of
// the build (a dispatcher-pod death whose in-catch finalize also failed, or a
// failure mode the catch never saw). Runs off-pod from a fresh cleanup pod; inert
// dispatcher-pod-only entries are skipped by the selector.
def sweepOrphanedSlurmResources(pipeline) {
    // Scope to this subsystem's SLURM job/node entries: the ledger is shared
    // build-wide, so filter by type as well as a live job/node handle rather than
    // passing any entry that merely happens to carry a jobUID/nodeName field.
    resourceLedger.reconcile(pipeline,
        { (it.type == 'slurmJob' || it.type == 'slurmNode') && (it.jobUID || it.nodeName) },
        { p, entry -> reconcileSlurmResource(p, entry) })
}

// Authoritative timeout signal: ask the SLURM controller (via sacct on the
// cluster login node) for a job's terminal state. Returns the uppercased
// primary state token -- e.g. "TIMEOUT", "COMPLETED", "FAILED", "NODE_FAIL",
// "OUT_OF_MEMORY", "CANCELLED" -- or null when it can't be determined.
//
// Best-effort: SSH/sacct errors return null so callers fall back to the
// duration heuristic. Propagate pipeline interruptions and agent loss.
def querySlurmJobState(def pipeline, SlurmCluster cluster, String clusterName, String slurmJobID) {
    if (!isValidSlurmJobId(slurmJobID)) {
        return null
    }
    String state = null
    try {
        CloudManager.withSlurmFrontendFailover(pipeline, clusterName, cluster) { remote ->
            // -X: allocation row only (skip .batch/.extern steps). -Pn:
            // parsable, no header. First line's first token is the job state;
            // SLURM renders cancellations as "CANCELLED by <uid>", so we keep
            // only the leading token.
            def out = LocalTimeout.convert("query the SLURM job state") { Utils.exec(
                pipeline,
                script: Utils.sshUserCmd(remote, "\"sacct -j ${slurmJobID} --format=State -Pn -X || true\""),
                returnStdout: true,
            ) }?.trim()
            if (out) {
                state = out.readLines()[0]?.trim()?.tokenize(' ')?.getAt(0)?.toUpperCase(java.util.Locale.ROOT)
            }
        }
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        if (trtllm_utils.hasAgentOfflineFailure(e)) throw e
        pipeline.echo("[INFRA-RETRY] Could not query SLURM job ${slurmJobID} state via sacct: ${e.message}")
    }
    return state
}

boolean isNonTerminalSlurmState(String state) {
    return state != null && SLURM_NON_TERMINAL_STATES.contains(state.toUpperCase(java.util.Locale.ROOT))
}

def runLLMTestlistWithAgent(pipeline, platform, testList, config=VANILLA_CONFIG, stageName="Undefined", splitId=1, splits=1, gpuCount=1, skipInstallWheel=false, String postTag="", boolean useClusterDurations=false, Map placementContext=null, Map retryContext=null)
{
    SlurmPartition partition = SlurmConfig.resolvePlatform(platform)
    SlurmCluster cluster = SlurmConfig.clusterConfig[partition.clusterName]

    // Record which cluster this attempt ran on so a failed node is remembered
    // against its own cluster (auto: platforms pick a cluster at random per attempt).
    if (placementContext != null) {
        placementContext.lastSlurmClusterName = partition.clusterName
    }

    def entrypoint = SlurmConfig.containerRuntimeToEntrypoint[cluster.containerRuntime]

    // Create a unique suffix for the instance, node name and workspace
    String customSuffix = "${getShortenedJenkinsInstanceName()}-${env.BUILD_TAG}-${UUID.randomUUID().toString().replaceAll("-", "").substring(0, 6)}".toLowerCase()
    def nodeName = "${cluster.host}-test-${customSuffix}"
    def customWorkspace = "/tmp/${nodeName}"
    def nodeSecret = CloudManager.createNode(nodeName, customWorkspace)

    def slurmJobID = null
    def dockerArgs = null
    Throwable primaryError = null

    try {
        // Run ssh command to start node in desired cluster via SLURM.
        // Prepare Container runs first (inside the same SSH session) so that the fat sqsh
        // is on disk before the GPU agent job starts and slurm_install.sh checks for it.
        CloudManager.withSlurmFrontendFailover(pipeline, partition.clusterName, cluster) { remote ->

            def tarName = BUILD_CONFIGS[config][TARNAME]
            // The fat sqsh replaces the download in runLLMTestlistOnPlatformImpl, so it
            // must bake the same build that function would have fetched.
            def llmTarArtifactPath = cluster.fatBuilderArgs != null ? boltedTarArtifactPath(pipeline, config, tarName) : null
            def llmPath = sh(script: "realpath .", returnStdout: true).trim()
            def llmSrcLocal = "${llmPath}/TensorRT-LLM/src"
            def agentJobWorkspace = "/home/svc_tensorrt/bloom/scripts/${nodeName}"
            def scriptFatBuildLocalPath = "${llmSrcLocal}/jenkins/scripts/fat_build_inline.sh"
            def scriptFatBuildPathNode = "${agentJobWorkspace}/${nodeName}-fat_build_inline.sh"
            def scriptFatBuildSbatchPathLocal = Utils.createTempLocation(pipeline, "./fat_build_sbatch.sh")
            def scriptFatBuildSbatchPathNode = "${agentJobWorkspace}/${nodeName}-fat_build_sbatch.sh"
            def scriptPreparePathLocal = Utils.createTempLocation(pipeline, "./prepare_container.sh")
            def scriptPreparePathNode = "${agentJobWorkspace}/${nodeName}-prepare_container.sh"
            def scriptFatBuildBodyLocalPath = "${llmSrcLocal}/jenkins/scripts/fat_build_sbatch_body.sh"
            def scriptFatBuildBodyPathNode = "${agentJobWorkspace}/${nodeName}-fat_build_sbatch_body.sh"
            def scriptPrepareBodyLocalPath = "${llmSrcLocal}/jenkins/scripts/prepare_container.sh"
            def scriptPrepareBodyPathNode = "${agentJobWorkspace}/${nodeName}-prepare_container_body.sh"
            def scriptFetchHelperPathNode = "${agentJobWorkspace}/${nodeName}-fetch_build_artifact.sh"
            def fatArtifactoryNetrcPathNode = "${agentJobWorkspace}/fat-artifactory-netrc"
            // Named once the package is unpacked, since the name hashes its builder script.
            def fatSqshPath = null

            stage("Initialize Test") {
                println("Selected Cluster: ${cluster.name}")
                LocalTimeout.convert("create the agent job workspace") { Utils.exec(pipeline, script: Utils.sshUserCmd(remote, "\"mkdir -p ${agentJobWorkspace}\""), numRetries: 3) }

                if (cluster.fatBuilderArgs != null) {
                    LocalTimeout.run(pipeline, 30, "package download") {
                        fetchBuildArtifact(pipeline, llmTarArtifactPath, "${llmPath}/${tarName}")
                    }
                    sh "cd ${llmPath} && tar -zxf ${tarName}"
                    fatSqshPath = computeFatSqshPath("${cluster.scratchPath}/users/svc_tensorrt/fat_sqsh", llmTarArtifactPath, scriptFatBuildLocalPath).path

                    Utils.exec(pipeline, script: "echo 'Script to build fat sqsh inline:' && cat ${scriptFatBuildLocalPath}")
                    Utils.copyFileToRemoteHost(pipeline, remote, scriptFatBuildLocalPath, scriptFatBuildPathNode, true)

                    // Must match the agent's enroot form, or the two import separate
                    // copies of the same base sqsh.
                    def container = LLM_DOCKER_IMAGE
                    if (cluster.containerRuntime.toString() == "ENROOT") {
                        container = LLM_DOCKER_IMAGE
                            .replace("${ARTIFACTORY_DOCKER_HOST}/", "${ARTIFACTORY_DOCKER_HOST}#")
                    }
                    def containerDir = "${cluster.scratchPath}/users/svc_tensorrt/containers"
                    def fatBuildLogPath = SlurmConfig.getOutputFilePath("${cluster.homeDir}/slurm-logs", "${nodeName}-fat_build")

                    Utils.copyFileToRemoteHost(pipeline, remote, scriptFatBuildBodyLocalPath, scriptFatBuildBodyPathNode, true)
                    Utils.copyFileToRemoteHost(pipeline, remote, scriptPrepareBodyLocalPath, scriptPrepareBodyPathNode, true)
                    Utils.copyFileToRemoteHost(pipeline, remote, readHelperPath(pipeline), scriptFetchHelperPathNode, true)
                    deliverFatBuilderNetrc(pipeline, remote, fatArtifactoryNetrcPathNode)

                    def scriptFatBuildSbatchContent = generateFatBuildSbatchScript(
                        fatBuildLogPath: fatBuildLogPath,
                        fatBuilderArgs: cluster.fatBuilderArgs,
                        containerDir: containerDir,
                        container: container,
                        fatSqshPath: fatSqshPath,
                        llmTarArtifactPath: llmTarArtifactPath,
                        fatBuildScriptPathNode: scriptFatBuildPathNode,
                        tarName: tarName,
                        fetchHelperPathNode: scriptFetchHelperPathNode,
                        artifactoryNetrcPathNode: fatArtifactoryNetrcPathNode,
                        fatBuildBodyPathNode: scriptFatBuildBodyPathNode,
                        pipIndexUrl: env.PIP_INDEX_URL
                    )
                    pipeline.writeFile(file: scriptFatBuildSbatchPathLocal, text: scriptFatBuildSbatchContent)
                    Utils.exec(pipeline, script: "echo 'Fat builder sbatch script:' && cat ${scriptFatBuildSbatchPathLocal}")
                    Utils.copyFileToRemoteHost(pipeline, remote, scriptFatBuildSbatchPathLocal, scriptFatBuildSbatchPathNode, true)

                    def scriptPrepareContent = generateFatPrepareScript(
                        fatSqshPath: fatSqshPath,
                        fatBuildSbatchPathNode: scriptFatBuildSbatchPathNode,
                        fatBuildLogPath: fatBuildLogPath,
                        artifactoryNetrcPathNode: fatArtifactoryNetrcPathNode,
                        prepareBodyPathNode: scriptPrepareBodyPathNode
                    )
                    pipeline.writeFile(file: scriptPreparePathLocal, text: scriptPrepareContent)
                    Utils.exec(pipeline, script: "echo 'Prepare Container script:' && cat ${scriptPreparePathLocal}")
                    Utils.copyFileToRemoteHost(pipeline, remote, scriptPreparePathLocal, scriptPreparePathNode, true)
                } else {
                    echo "No fat sqsh builder configured for cluster ${cluster.name}; skipping fat sqsh script preparation."
                }
            }

            // Runs on every attempt: prepare_container.sh exits immediately if the fat
            // sqsh already exists, and a retry whose attempt 1 died before the build
            // still needs one.
            stage("[${stageName}] Prepare Container") {
                if (cluster.fatBuilderArgs != null) {
                    try {
                        Utils.exec(
                            pipeline,
                            timeout: false,
                            script: Utils.sshUserCmd(remote, scriptPreparePathNode),
                            numRetries: 3
                        )
                    } catch (InterruptedException e) {
                        throw e
                    } catch (Exception e) {
                        echo "[Prepare Container] Non-fatal failure: ${e.message}. GPU agent job will fall back to base sqsh + full install."
                    }
                } else {
                    echo "No fat sqsh builder configured; skipping Prepare Container."
                }
            }

            stage('Request Node Via Slurm') {
                def jenkinsSetupPath = Utils.copyLibraryResource(pipeline, entrypoint)

                Utils.exec(pipeline, script: "cat ${jenkinsSetupPath}")

                Utils.copyFileToRemoteHost(pipeline, remote, jenkinsSetupPath, "/home/svc_tensorrt/bloom/scripts/${nodeName}-${entrypoint}", true)

                Utils.exec(pipeline, script: "echo Sleeping before Slurm job submission; sleep \$((RANDOM % 29 + 1))")

                // Enroot needs artifactory auth. Use a per-job config dir (nodeName is
                // unique) — never the shared ~/.config/enroot, which races across jobs.
                // ENROOT_CONFIG_PATH is exported in the sbatch submit shell so Slurm
                // propagates it into the agent setup script (--export=ALL by default).
                def enrootConfigDir = null
                if (cluster.containerRuntime.toString() == "ENROOT") {
                    enrootConfigDir = "${cluster.scratchPath}/users/svc_tensorrt/enroot-config-${nodeName}"
                    withCredentials([usernamePassword(
                        credentialsId: ARTIFACTORY_CREDENTIALS_ID,
                        usernameVariable: 'ARTIFACTORY_USER',
                        passwordVariable: 'ARTIFACTORY_PASSWORD'
                    )]) {
                        def credsLocal = Utils.createTempLocation(pipeline, "./enroot_credentials_slurm-${nodeName}")
                        withEnv([
                            "ENROOT_CREDS_PATH=${credsLocal}",
                            "ARTIFACTORY_DOCKER_HOST=${ARTIFACTORY_DOCKER_HOST}",
                        ]) {
                            Utils.exec(pipeline, script: '''
                                set +x
                                umask 077
                                cat > "$ENROOT_CREDS_PATH" <<EOF
                                machine ${ARTIFACTORY_DOCKER_HOST} login ${ARTIFACTORY_USER} password ${ARTIFACTORY_PASSWORD}
                                EOF
                            '''.replaceAll("\\n\\s*", "\n"))
                        }
                        LocalTimeout.convert("create the enroot config directory") { Utils.exec(pipeline, script: Utils.sshUserCmd(remote, Utils.bashWrappedRemoteCmd("mkdir -p '${enrootConfigDir}'"))) }
                        Utils.copyFileToRemoteHost(
                            pipeline,
                            remote,
                            credsLocal,
                            "${enrootConfigDir}/.credentials"
                        )
                    }
                }

                def mounts = getMountListForSlurmTest(cluster, false).join(",")

                def containerImageForAgent = LLM_DOCKER_IMAGE
                if (cluster.containerRuntime.toString() == "ENROOT") {
                    containerImageForAgent = LLM_DOCKER_IMAGE
                        .replace("${ARTIFACTORY_DOCKER_HOST}/", "${ARTIFACTORY_DOCKER_HOST}#")
                }
                // Run the agent inside the pre-built fat sqsh (TRT-LLM + pip deps baked in).
                // ENROOT only: a .sqsh path is not a valid image for a Docker runtime.
                if (cluster.fatBuilderArgs != null && cluster.containerRuntime.toString() == "ENROOT") {
                    echo "Fat sqsh check: ${fatSqshPath}"
                    // Simple SSH check: just test the pre-computed literal path.
                    def fatCheckResult = LocalTimeout.convert("check the fat sqsh") { Utils.exec(
                        pipeline,
                        returnStdout: true,
                        script: Utils.sshUserCmd(
                            remote,
                            "\"test -f '${fatSqshPath}' && echo '${fatSqshPath}' || echo MISSING\""
                        )
                    ) }.trim()
                    if (fatCheckResult != "MISSING" && fatCheckResult) {
                        echo "Fat sqsh ready; using it as agent container image: ${fatCheckResult}"
                        containerImageForAgent = fatCheckResult
                    } else {
                        echo "Fat sqsh not ready; falling back to base image."
                    }
                }

                def clusterExcludes = placementContext?.excludedSlurmNodeListsByCluster?.get(partition.clusterName)
                if (clusterExcludes) {
                    echo "[INFRA-RETRY] ${stageName}: requesting SLURM retry placement exclusion: ${trtllm_utils.buildSlurmExcludeArg(clusterExcludes)}"
                }
                def submitPartition = SlurmConfig.withSlurmPlacementArgs(pipeline, remote, partition, clusterExcludes)

                def slurmCommand = SlurmConfig.generateCommand(cluster, submitPartition, nodeSecret, nodeName, Jenkins.instance.rootUrl, containerImageForAgent, mounts)

                def slurmSubmitCommand = slurmCommand
                if (enrootConfigDir) {
                    slurmSubmitCommand = "export ENROOT_CONFIG_PATH='${enrootConfigDir}'; ${slurmCommand}"
                }
                slurmSubmitCommand = SlurmConfig.withGpuBudget(pipeline, partition.clusterName, slurmSubmitCommand, gpuCount)

                def slurmSubmitOutput = Utils.exec(
                    pipeline,
                    timeout: false,
                    script: Utils.sshUserCmd(
                        remote,
                        Utils.bashWrappedRemoteCmd(slurmSubmitCommand)
                    ),
                    returnStdout: true,
                    numRetries: 3
                )

                def jobIDs = slurmSubmitOutput
                    .readLines()
                    .collect { it.trim() }
                    .collectMany { line ->
                        def ids = []
                        def m1 = (line =~ /Submitted batch job (\d+)/)
                        if (m1) ids << m1[0][1]  // Extract the first captured group
                        def m2 = (line =~ /srun: job (\d+) (queued|has been allocated)/)
                        if (m2) ids << m2[0][1]  // Extract the first captured group
                        def m3 = (line =~ /SLURM_JOB_ID=(\d+)/)
                        if (m3) ids << m3[0][1]  // Extract the first captured group
                        def m4 = (line =~ /SLURM_JOBID=(\d+)/)
                        if (m4) ids << m4[0][1]  // Extract the first captured group
                        return ids
                    }

                slurmJobID = jobIDs ? jobIDs[-1] : null

                // Record the live SLURM job + Jenkins node so a dispatcher-pod death
                // can be reconciled off-pod (the in-pod cleanup can't reach the login
                // node once the pod is gone). Deregistered when cleanup actually runs.
                registerSlurmResource(stageName, [clusterName: partition.clusterName, nodeName: nodeName, slurmJobId: slurmJobID, usedSbatch: false])

                if (!isValidSlurmJobId(slurmJobID)) {
                    echo "Slurm job did not submit successfully. No job ID found.\nSubmission output:\n${slurmSubmitOutput}"
                    // The job never entered the SLURM queue, so nothing ran on any
                    // node: retryable infra by construction. Failing fast here also
                    // keeps the node-wait loop below (up to 15h) from polling a
                    // bogus job ID.
                    throw new InfraFailure(
                        "SLURM agent submission for ${stageName} produced no usable job ID " +
                        "(none or a non-numeric value in the submission output); " +
                        "the job never entered the queue.",
                        null, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-submit-no-jobid>")
                }
                Utils.exec(pipeline, script: "echo Slurm job ID: ${slurmJobID}")
                Utils.exec(pipeline, script: "echo Sleeping to allow agent initialization; sleep 30")
            }
        }

        // Wall-clock at which the SLURM job was first observed RUNNING.
        // Captured locally so it remains usable even when the controller
        // is later unreachable (the case the fallback exists for). Null until
        // Phase 1 confirms RUNNING; callers fall back to executeStartMs.
        def jobRunningStartMs = null

        stage('Check If Node Is Online') {
            CloudManager.withSlurmSshCredentialRemotes(pipeline, partition.clusterName, cluster) { remotes ->
                // Check the SLURM job once; if it is no longer active, raise a typed
                // InfraFailure(SLURM) so the retry layer routes it via instanceof (scope=SLURM).
                def checkSlurmJobActive = {
                    try {
                        CloudManager.withSlurmFrontendFailover(pipeline, remotes) { statusRemote ->
                            SlurmConfig.checkJobStatus(pipeline, cluster, slurmJobID, statusRemote)
                        }
                    } catch (InterruptedException e) {
                        throw e
                    } catch (Exception e) {
                        if (e.message?.contains("is no longer active")) {
                            def slurmLogPath = "/home/svc_tensorrt/slurm-logs/slurm-${slurmJobID}-${nodeName}.out"
                            CloudManager.withSlurmFrontendFailover(pipeline, remotes) { logRemote ->
                                echoRemoteLogTail(pipeline, logRemote, slurmLogPath)
                            }
                            throw new InfraFailure(
                                "${e.message}. Check SLURM logs at ${slurmLogPath} on ${cluster.host}",
                                e, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-job-inactive>"
                            )
                        }
                        // Otherwise, log the error but continue (SSH might be temporarily unavailable)
                        pipeline.echo("Warning: Could not check SLURM job status: ${e.message}")
                    }
                }

                // Phase 1: wait for the job to leave the queue (PENDING -> RUNNING), polling
                // every 3 min. The whole loop runs in a SINGLE shell step so a long queue wait
                // only adds one flow-node to the Blue Ocean graph (instead of one per iteration,
                // which overflowed the per-stage step cap). Release the held job every 10
                // iterations (~30 min). 300 iterations * 3 min = 15h budget.
                // Exit codes: 0 = job RUNNING, 3 = job no longer active, 4 = timed out.
                def sacctStateCmd = CloudManager.sshUserCmdWithSlurmFrontendFailover(remotes, "\"sacct -j ${slurmJobID} --format=State -Pn --allocations\"")
                def releaseCmd = CloudManager.sshUserCmdWithSlurmFrontendFailover(remotes, "\"scontrol release ${slurmJobID} || true\"")
                def waitRc = pipeline.sh(returnStatus: true, script: """
                    set +e
                    counter=0
                    while [ \$counter -lt 300 ]; do
                        # Avoid the job being stuck in the held state. Release every 10 iterations (~30 min).
                        if [ \$(( counter % 10 )) -eq 0 ]; then
                            ${releaseCmd} || true
                        fi
                        STATE=\$(${sacctStateCmd} | head -1 | cut -d'|' -f1 | awk '{print \$1}')
                        echo "[node-wait] iteration \$counter: SLURM job ${slurmJobID} state='\$STATE'"
                        case "\$STATE" in
                            RUNNING|COMPLETING)
                                echo "[node-wait] SLURM job ${slurmJobID} is running."
                                exit 0
                                ;;
                            PENDING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED|SIGNALING|STOPPED|"")
                                # Still queued, or a transient sacct/ssh hiccup (empty state): keep waiting.
                                ;;
                            *)
                                echo "[node-wait] SLURM job ${slurmJobID} is no longer active (state='\$STATE')."
                                exit 3
                                ;;
                        esac
                        counter=\$(( counter + 1 ))
                        # Wait 3 minutes before checking the job state again.
                        sleep 180
                    done
                    echo "[node-wait] Timed out waiting for SLURM job ${slurmJobID} to start."
                    exit 4
                """)

                // If the job reached a terminal state while queued, confirm via the canonical
                // status check so the exact typed InfraFailure(SLURM) is raised.
                if (waitRc == 3) {
                    checkSlurmJobActive()
                }
                if (waitRc != 0) {
                    error "SLURM job ${slurmJobID} did not reach RUNNING during the queue wait. Terminating the job."
                }

                // Phase 2: job is RUNNING; wait for the Jenkins agent to come online. isNodeOnline()
                // and Thread.sleep() emit no flow-nodes, so poll every 30s without bloating Blue
                // Ocean, and probe job status every ~3 min (every 6th iter) to fail fast if the
                // job dies during bring-up. 60 * 30s = 30 min.
                if (waitRc == 0) {
                    // Job is RUNNING: stamp the walltime-budget origin for the
                    // timeout duration fallback (within Phase 1's ~3min poll
                    // granularity of the true RUNNING transition).
                    jobRunningStartMs = System.currentTimeMillis()
                    def onlineCounter = 0
                    while (!CloudManager.isNodeOnline(nodeName) && onlineCounter < 60) {
                        Thread.sleep(30L * 1000L)
                        if (onlineCounter % 6 == 0) {
                            checkSlurmJobActive()
                        }
                        onlineCounter++
                    }
                }

                if (CloudManager.isNodeOnline(nodeName)) {
                    node(nodeName) {
                        sh """
                            env | sort
                            pwd && ls -alh
                            ls -alh ${env.WORKSPACE}
                            ls -alh ${env.WORKSPACE_TMP}
                        """

                        sh "nproc && free -g && hostname"
                        if (placementContext != null) {
                            placementContext.lastSlurmNodeList = sh(script: "hostname -f || hostname", returnStdout: true).trim()
                            echo "[INFRA-RETRY] ${stageName}: SLURM agent is running on ${placementContext.lastSlurmNodeList}"
                        }
                        echoNodeAndGpuInfo(pipeline, stageName)
                        sh "nvidia-smi && nvidia-smi -q && nvidia-smi topo -m"
                        // Use single quotes to avoid Jenkins variable expansion
                        sh 'echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"'
                        sh 'echo "NVIDIA_VISIBLE_DEVICES: $NVIDIA_VISIBLE_DEVICES"'
                        sh 'echo "NV_GPU: $NV_GPU"'

                        // Dynamically set GPU arguments based on environment variables
                        // https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html
                        // It's intentional to check NV_GPU first.
                        dockerArgs = sh(script: """
                            if [ -n "\$NV_GPU" ]; then
                                echo "--gpus '\\"device=\$NV_GPU\\"'"
                            elif [ -n "\$NVIDIA_VISIBLE_DEVICES" ] &&
                                [ "\$NVIDIA_VISIBLE_DEVICES" != "all" ] &&
                                [ "\$NVIDIA_VISIBLE_DEVICES" != "none" ] &&
                                [ "\$NVIDIA_VISIBLE_DEVICES" != "void" ]; then
                                echo "--gpus '\\"device=\$NVIDIA_VISIBLE_DEVICES\\"'"
                            elif [ -n "\$CUDA_VISIBLE_DEVICES" ]; then
                                echo "--gpus '\\"device=\$CUDA_VISIBLE_DEVICES\\"'"
                            else
                                echo "--gpus ${gpuCount}"
                            fi
                        """, returnStdout: true).trim()

                        if (cluster.host.contains("dlcluster")) {
                            dockerArgs += " " + sh(script: 'echo " -e NVIDIA_IMEX_CHANNELS=${NVIDIA_IMEX_CHANNELS:-0}"', returnStdout: true).trim()
                            if (fileExists('/dev/gdrdrv')) {
                                dockerArgs += " --device=/dev/gdrdrv:/dev/gdrdrv"
                            }
                        }
                        if (fileExists('/home/scratch.trt_llm_data_ci')) {
                            dockerArgs += " -v /home/scratch.trt_llm_data_ci:/scratch.trt_llm_data:ro "
                        } else if (fileExists('/home/scratch.trt_llm_data')) {
                            dockerArgs += " -v /home/scratch.trt_llm_data:/scratch.trt_llm_data:ro "
                        } else {
                            echo "Existing TRT-LLM data scratch mount points cannot be set up in this cluster, ignore..."
                        }
                    }

                    dockerArgs = "${dockerArgs} " +
                        "--cap-add=SYS_ADMIN " +
                        "--ipc=host " +
                        "--entrypoint=\"\" " +
                        "--security-opt seccomp=unconfined " +
                        "-u root:root " +
                        "-v /tmp/ccache:${CCACHE_DIR}:rw " +
                        "-v /tmp/pipcache/http-v2:/root/.cache/pip/http-v2:rw " +
                        "--cap-add=SYSLOG"

                    echo "Final dockerArgs: ${dockerArgs}"

                    if (cluster.containerRuntime.toString() == "ENROOT" && slurmJobID) {
                        def setupLogPath = "/home/svc_tensorrt/slurm-logs/slurm-${slurmJobID}-${nodeName}.out"
                        def enrootLog = LocalTimeout.convert("read the enroot setup log") { Utils.exec(
                            pipeline,
                            script: CloudManager.sshUserCmdWithSlurmFrontendFailover(remotes, Utils.bashWrappedRemoteCmd("grep '\\[ENROOT\\]' ${setupLogPath} 2>/dev/null || true")),
                            returnStdout: true,
                            numRetries: 3
                        ) }.trim()
                        if (enrootLog) {
                            echo "[Enroot setup log]\n${enrootLog}"
                        }
                    }
                } else {
                    def setupLogPath = "/home/svc_tensorrt/slurm-logs/slurm-${slurmJobID}-${nodeName}.out"
                    try {
                        CloudManager.withSlurmFrontendFailover(pipeline, remotes) { logRemote ->
                            echoRemoteLogTail(pipeline, logRemote, setupLogPath)
                        }
                    } catch (InterruptedException e) {
                        throw e
                    } catch (Exception logEx) {
                        if (trtllm_utils.hasAgentOfflineFailure(logEx)) throw logEx
                        echo "Ignorable warning: could not retrieve ${setupLogPath}: ${logEx.message}"
                    }
                    throw new InfraFailure(
                        "SLURM agent ${nodeName} for job ${slurmJobID} did not come online within 30 minutes " +
                        "after the job started. Check SLURM logs at ${setupLogPath} on ${cluster.host}.",
                        null, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-agent-online-timeout>"
                    )
                }
            }
        }

        def slurmRunner = null
        echo "${stageName} Slurm partition timeout: ${partition.time}"
        def partitionTimeout = partition?.time ? partition.time : SlurmConfig.DEFAULT_TIMEOUT_SHORT
        if (cluster.containerRuntime.toString() == "DOCKER") {
            slurmRunner = runInDockerOnNodeMultiStage(LLM_DOCKER_IMAGE, nodeName, dockerArgs, partitionTimeout, true)
        } else if (cluster.containerRuntime.toString() == "ENROOT") {
            slurmRunner = runInEnrootOnNode(nodeName, partitionTimeout)
        } else {
            throw new Exception("Unsupported container runtime: ${cluster.containerRuntime}")
        }
        long executeStartMs = System.currentTimeMillis()
        // Classify before junit suppression so reporting and retry use the same
        // verdict. The allocation normally stays RUNNING until cleanup, so only
        // timeout state or failure evidence can determine the failure category.
        // The outer catch handles failures that never reached the task runner.
        boolean slurmFailureClassified = false
        def classifySlurmFailure = { Throwable err ->
            slurmFailureClassified = true
            def classified = FailureClassifier.classify(err, InfraFailure.SLURM)
            if (classified instanceof PipelineInterruption) {
                return err
            }
            if (err instanceof TrtllmCiException) {
                return classified
            }
            // Measure elapsed from when the job was first observed RUNNING; fall back
            // to executeStartMs if the RUNNING stamp was never set.
            long timeoutBaselineMs = (jobRunningStartMs ?: executeStartMs) as long
            long elapsedMin = Math.floorDiv(System.currentTimeMillis() - timeoutBaselineMs, 60000L)
            Integer walltimeMin = (partition?.time ?: SlurmConfig.DEFAULT_TIMEOUT_SHORT) as Integer
            def slurmState = querySlurmJobState(pipeline, cluster, partition.clusterName, slurmJobID)

            if (slurmState == "TIMEOUT") {
                return new UserFailure(
                    "SLURM job ${slurmJobID} for ${stageName} ended in state TIMEOUT " +
                    "(hit partition walltime ${walltimeMin}min); treating as a test timeout, not retrying. " +
                    "Original failure: ${err.message}",
                    err)
            }

            if (slurmState == null && walltimeMin != null
                    && elapsedMin >= (long)(SLURM_TIMEOUT_RETRY_FRACTION * walltimeMin)) {
                return new UserFailure(
                    "SLURM job ${slurmJobID} for ${stageName} ran ${elapsedMin}min " +
                    "(>= ${(int)(SLURM_TIMEOUT_RETRY_FRACTION * 100)}% of the ${walltimeMin}min walltime) and " +
                    "the SLURM controller was unreachable for an authoritative state; treating as a likely " +
                    "timeout, not retrying. Original failure: ${err.message}",
                    err)
            }

            echo "[INFRA-RETRY] ${stageName}: SLURM job ${slurmJobID} state=${slurmState ?: 'unknown'}, " +
                 "ran ${elapsedMin}min of ${walltimeMin}min walltime; classifying failure evidence."
            return classifyFailure(pipeline, err, InfraFailure.SLURM, retryContext)
        }
        try {
            withEnv([
                "TRTLLM_CI_RUNTIME_IMAGE=${LLM_DOCKER_IMAGE}",
                "PHASE_TIMELINE_CLUSTER=${partition.clusterName ?: ''}",
                "PHASE_TIMELINE_LOGIN_HOST=${cluster?.host ?: ''}",
                "PHASE_TIMELINE_SLURM_JOB_ID=${slurmJobID ?: ''}",
            ]) {
                executeLLMTestOnSlurm(pipeline, platform, testList, config, stageName, splitId, splits, skipInstallWheel, slurmRunner, postTag, useClusterDurations, retryContext, classifySlurmFailure)
            }
        } catch (InterruptedException e) {
            throw e
        } catch (Exception e) {
            // A test-execution failure was already labeled inside the task runner, so
            // this attempt's junit suppression and the retry loop see the same typed
            // failure -- just propagate it. Failures raised outside the task runner
            // (image pull, node/agent bring-up, etc.) were never labeled, so classify
            // them here on the agent.
            Throwable classified = (slurmFailureClassified || e instanceof TrtllmCiException ? e : classifySlurmFailure(e))
            throw classified
        }
    } catch (InterruptedException e) {
        primaryError = e
        throw e
    } catch (Exception e) {
        primaryError = e
        throw e
    } finally {
        preservePrimaryFailure(primaryError) {
        // Resource cleanup must run even if SLURM metadata capture is interrupted.
        try {
            // Back on the dispatcher pod, where no test runs, delete the checkpoints of an attempt
            // that uploaded its final archive on the agent.
            if (CHECKPOINT_DELETES_ON_DISPATCHER.remove("${stageName}${postTag}".toString())) {
                deleteProgressArtifact(pipeline, stageName, postTag)
            }
            captureSlurmJobNodeList(pipeline, cluster, partition.clusterName, slurmJobID, placementContext, stageName)
        } finally {
            stage("Clean Up Slurm Resource") {
                // A pending stage failure should be reported promptly. Otherwise,
                // retry transient cleanup failures before leaving recovery to the sweep.
                int cleanupAttempts = primaryError == null ? 3 : 1
                retry(cleanupAttempts) {
                    try {
                        cleanUpNodeResources(pipeline, cluster, partition.clusterName, nodeName, slurmJobID)
                    } catch (InterruptedException e) {
                        throw e
                    } catch (Exception e) {
                        // Keep the cleanup failure typed
                        // so its cause and scope survive if all attempts fail; the outer
                        // preservePrimaryFailure then retains any original stage failure.
                        throw new InfraFailure(
                            "Error during clean up SLURM resources: ${e.getMessage()}.",
                            e, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-cleanup-failure>")
                    }
                }
            }
            // Reaching here means cleanup succeeded within its retry budget. If all
            // attempts fail, the throw skips deregistration and leaves the entry for sweep.
            deregisterSlurmResource(stageName, nodeName)
        }
        }
    }
}

def executeLLMTestOnSlurm(pipeline, platform, testList, config=VANILLA_CONFIG, stageName="Undefined", splitId=1, splits=1, skipInstallWheel=false, runner, String postTag="", boolean useClusterDurations=false, Map retryContext=null, Closure classifySlurmFailure=null)
{
    runner {
        // TODO: refactor the finallyRunner to reuse within slurm or nonslurm job.
        cacheErrorAndUploadResult(pipeline, stageName, {
            try {
                runLLMTestlistOnPlatformImpl(pipeline, platform, testList, config, stageName, splitId, splits, skipInstallWheel, postTag, useClusterDurations, retryContext)
            } catch (InterruptedException e) {
                throw e
            } catch (Exception e) {
                // Classify before result handling; the classifier preserves
                // interruptions, including those wrapped in another exception.
                if (classifySlurmFailure == null) {
                    throw e
                }
                throw classifySlurmFailure(e)
            }
        }, {
            // If the execution test list is null, remove the test result xml
            sh """
                ls -al ${stageName}/
                if ! grep -q '<testcase' ${stageName}/results.xml; then
                    rm ${stageName}/results.xml || true
                fi
            """
            def llmPath = sh (script: "realpath .", returnStdout: true).trim()
            def llmSrc = "${llmPath}/${LLM_ROOT}${config}/TensorRT-LLM/src"
            // CPP tests will generate test result in ${llmSrc}/cpp/build_backup/, move these files to job result folder
            sh "ls -al ${llmSrc}/cpp/build_backup/ || true"
            sh "ls -al ${llmSrc}/cpp/build/ || true"
            // Sed for CPP test result
            sh "cd ${llmSrc}/cpp/build_backup/ && sed -i 's/\" classname=\"/\" classname=\"${stageName}./g' *.xml || true"
            sh "cd ${llmSrc}/cpp/build_backup/ && sed -i 's/testsuite name=\"[^\"]*\"/testsuite name=\"${stageName}\"/g' *.xml || true"
            // Sed for Pytest result
            sh "cd ${stageName} && sed -i 's/testsuite name=\"pytest\"/testsuite name=\"${stageName}\"/g' *.xml || true"
            // Copy CPP test result
            sh "cp ${llmSrc}/cpp/build_backup/*.xml ${stageName} || true"
            sh "ls -al ${stageName}/"
            uploadPhaseTimeline(llmSrc, "${stageName}/phase_timeline.jsonl", stageName, "agent", postTag)
        }, false, postTag, true, retryContext, true)
    }
}
// End of Methods to run Slurm job with Jenkins Agent

def getNodeArgs(int nodeCount, int gpuCount, boolean setSegment = false) {
    int gpusPerNode = ((gpuCount / nodeCount) as BigDecimal).setScale(0, BigDecimal.ROUND_CEILING).intValue()
    def args = nodeCount == 1 ? [
        "--nodes=${nodeCount}",
        "--gpus-per-node=${gpuCount}"
    ] : [
        "--nodes=${nodeCount}",
        "--ntasks=${gpuCount}",
        "--ntasks-per-node=${gpusPerNode}",
        "--gpus-per-node=${gpusPerNode}",
    ]
    if (setSegment && gpuCount > 1) {
        args += ["--segment=${nodeCount}"]
    }
    return args
}

def getPytestBaseCommandLine(
    String llmSrc,
    String stageName,
    String waivesFilePath,
    String outputPath,
    String coverageConfigFile,
    String pytestUtil = "",
    List<String> extraArgs = [],
    int containerPortStart = 0,
    int containerPortNum = 0
) {
    def extraInternalEnv = ""
    def pytestTestTimeout = "3600"
    def cbtsMode = isCbtsStage(stageName)
    def cbtsMpiLauncher = cbtsMode && pytestUtil.endsWith("/trtllm-llmapi-launch")

    // TRT uses half of the host logic cores for engine building which is bad for multi-GPU machines.
    extraInternalEnv = "__LUNOWUD=\"-thread_pool_size=${TESTER_CORES}\""
    if (stageName.startsWith("CPU-")) {
        extraInternalEnv += " OMP_NUM_THREADS=${TESTER_CPU_ONLY_CORES}"
        extraInternalEnv += " MKL_NUM_THREADS=${TESTER_CPU_ONLY_CORES}"
    } else if (!stageName.contains("Perf") && !stageName.startsWith("NGC-Release-Image-")) {
        // Keep performance measurements and release image smoke tests on the user defaults.
        extraInternalEnv += " TRTLLM_FLASHINFER_CCACHE=$FLASHINFER_CCACHE_DEFAULT"
    }
    // CPP test execution is timing out easily, so we always override its internal timeout to the same value as pytest
    extraInternalEnv += " CPP_TEST_TIMEOUT_OVERRIDDEN=${pytestTestTimeout}"
    // Enable NCCL debug information for multi-GPU tests
    extraInternalEnv += " NCCL_DEBUG=INFO"
    // Pass stage name to perf sanity tests for OpenSearch tracking
    extraInternalEnv += " stageName=${stageName}"
    // Let the test fixtures install optional media deps (opencv / av / ffmpeg).
    extraInternalEnv += " TRTLLM_AUTO_INSTALL_MEDIA_DEPS=1"
    // Persist the AutoTuner profiling cache to a CONTAINER-LOCAL, volatile path so
    // that repeated tactic profiling is reused across testcases within one stage.
    // /tmp lives on the container overlay (srun --no-container-mount-home / fresh
    // pod), so the cache is never written to the host and vanishes when the stage
    // container is destroyed. Never point this at a bind-mounted / shared path:
    // the AutoTuner cache uses fcntl.lockf, which is unreliable over NFS.
    extraInternalEnv += " TLLM_AUTOTUNER_CACHE_PATH=/tmp/trtllm_autotuner_cache/autotuner_cache.json"
    // CBTS stages put cbts_plugin/sitecustomize (bare-importable guest hooks) plus the cbts
    // package itself on PYTHONPATH (via ${VAR:-} for set -u safety), plus the config env vars
    // sitecustomize.py reads in subprocesses. The context channel's address is created and
    // exported by the plugin itself.
    if (cbtsMode) {
        def cbtsDir = "${llmSrc}/jenkins/scripts/cbts"
        def cbtsInjectorsDir = "${cbtsDir}/cbts_injectors"
        extraInternalEnv += " PYTHONPATH=${cbtsInjectorsDir}:${cbtsDir}:\${PYTHONPATH:-}"
        extraInternalEnv += " CBTS_COVERAGE_CONFIG=${coverageConfigFile}"
        // Names the stage the coverage is attributed to, and tells sitecustomize.py what this
        // process is. sitecustomize.py consumes the role, so the pool workers and servers this
        // pytest spawns start unlabelled and are treated as product processes.
        extraInternalEnv += " CBTS_STAGE=${stageName}"
        if (!cbtsMpiLauncher) {
            extraInternalEnv += " CBTS_PROCESS_ROLE=outer_pytest"
        }
    }

    // Container port allocation environment variables for avoiding port conflicts
    def portEnvVars = ""
    if (containerPortStart > 0 && containerPortNum > 0) {
        portEnvVars = "CONTAINER_PORT_START=${containerPortStart} CONTAINER_PORT_NUM=${containerPortNum}"
    }

    def jUnitLogging = "out-err"
    if (ENABLE_UPLOAD_TEST_RESULTS) {
        jUnitLogging = "all"
    }

    def testCmdLine = [
        "LLM_ROOT=${llmSrc}",
        "LLM_BACKEND_ROOT=${llmSrc}/triton_backend",
        "LLM_MODELS_ROOT=${MODEL_CACHE_DIR}",
        "MODEL_CACHE_DIR=${MODEL_CACHE_DIR}",
        "COLUMNS=300",
        extraInternalEnv,
        portEnvVars,
        pytestUtil,
        cbtsMpiLauncher ? "env CBTS_PROCESS_ROLE=outer_pytest pytest" : "pytest",
        "-vv",
        testFilter[(DETAILED_LOG)] ? "-s" : "",
        "--timeout-method=thread",
        "--apply-test-list-correction",
        "--timeout=${pytestTestTimeout}",
        "--rootdir ${llmSrc}/tests/integration/defs",
        "--test-prefix=${stageName}",
        "--waives-file=${waivesFilePath}",
        "--output-dir=${outputPath}/",
        "--csv=${outputPath}/report.csv",
        "-o junit_logging=${jUnitLogging}",
        // The outer pytest never runs xdist workers. With xdist loaded, pytest-rerunfailures opens a
        // localhost status-DB listener whose per-connection threads fail the thread-leak check.
        "-p no:xdist",
        // Coverage capture: eligible CBTS stages instrument via cbts_plugin / sitecustomize.
        cbtsMode ? "-p cbts_plugin" : "",
        "--periodic-junit",
        // Keep an existing report path out of pytest's initial collection-path discovery.
        "--periodic-junit-xmlpath=${outputPath}/results.xml",
        "--periodic-batch-size=1",
        "--periodic-save-unfinished-test",
        // Reruns redirect --periodic-junit-xmlpath elsewhere but inherit this
        // flag unchanged, so every attempt shares one unfinished_test.txt.
        "--periodic-unfinished-test-path=${outputPath}/unfinished_test.txt",
        "--periodic-hang-traceback",
    ]

    if (stageName.contains("-Ray-")) {
        testCmdLine += ["--run-ray"]
    }
    // PackageSanityCheck and the NGC image sanity tests validate an alternative environment against
    // basic cases, so the normal cpu_only / not-cpu_only split does not apply.
    def unittestMarkExpr = (stageName.startsWith("CPU-")) ? "cpu_only" :
        (stageName =~ /PackageSanityCheck|-Sanity-Test/) ? "" : "not cpu_only"
    if (!isPostMergeStage(stageName)) {
        unittestMarkExpr = unittestMarkExpr ? "(${unittestMarkExpr}) and not post_merge" : "not post_merge"
    }
    testCmdLine += ["--unittest-markexpr='${unittestMarkExpr}'"]
    if (extraArgs) {
        testCmdLine += extraArgs
    }
    if (stageName.contains("-CPP-") && !isInfraDryRun()) {
        testCmdLine += ["${llmSrc}/tests/integration/defs/cpp"]
    }
    return testCmdLine as String[]
}

def getMountListForSlurmTest(SlurmCluster cluster, boolean useSbatch = false)
{
    def mounts = []

    // mounts for SLURM job submission and logs
    if (useSbatch) {
        mounts += [
            "/home/svc_tensorrt/bloom/scripts",
        ]
    } else {
        mounts += [
            "/home/svc_tensorrt/bloom/scripts",
            "/home/svc_tensorrt/slurm-logs",
        ]
    }

    // data/cache mounts
    if (cluster.containerRuntime.toString() == "DOCKER") {
        mounts += [
            "/home/scratch.trt_llm_data_ci:/scratch.trt_llm_data:ro",
        ]
    } else if (cluster.containerRuntime.toString() == "ENROOT") {
        if (!cluster.scratchPath) {
            throw new Exception("Scratch path is not set for cluster: ${cluster.name}")
        }
        mounts += [
            "${cluster.scratchPath}:/scratch.trt_llm_data:ro",
        ]
    } else {
        throw new Exception("Unsupported container runtime: ${cluster.containerRuntime}")
    }

    // TODO: Add mounts for different cache directories like pip, triton, etc.

    return mounts
}

// Returns the path of the read helper, jenkins/scripts/fetch_build_artifact.sh from the run's
// commit, in the node's temporary directory, which workspace resets and package extraction leave
// alone. Unstashes it there the first time.
def readHelperPath(pipeline)
{
    def helperDir = "${pipeline.pwd(tmp: true)}/fetch-build-artifact"
    def helper = "${helperDir}/fetch_build_artifact.sh"
    if (!pipeline.fileExists(helper)) {
        pipeline.dir(helperDir) {
            pipeline.unstash(FETCH_BUILD_ARTIFACT_STASH)
        }
    }
    return helper
}

// Reads one build artifact or test result from artifactory.nvidia.com with the read helper, which
// checks each download against the SHA-1 that the location reports. The helper's netrc lives in
// the node's temporary directory beside the helper, and is removed before this returns.
//
// "download" writes dest and returns null. "exists" writes nothing and returns "<url> <sha1>" of
// the file. Both fail the step at once on a final failure of the helper,
// such as FETCH_ABSENT or a rejected credential, and on FETCH_TRANSFER_FAILED once the helper's
// and llmExecStepWithRetry's retries are spent. "download-status" downloads like "download" but
// returns the helper's final exit status instead of failing: 0 when dest is written, otherwise one
// of the exit codes the helper names, and FETCH_TRANSFER_FAILED once the retries are spent.
// "properties" writes the properties JSON to dest and returns the helper's exit status instead of
// failing: 0 when found, otherwise one of the exit codes the helper names, such as FETCH_ABSENT
// when the location has no properties for it.
//
// "list" returns the files directly in artifactPath, one name per line.
def fetchBuildArtifact(pipeline, String artifactPath, String dest, String mode = "download")
{
    if (!(mode in ["download", "download-status", "exists", "properties", "list"])) {
        pipeline.error("fetchBuildArtifact: unknown mode '${mode}'")
    }
    def helper = readHelperPath(pipeline)
    def helperOption = mode in ["exists", "properties", "list"] ? " --${mode}" : ""
    def command = "bash '${helper}'${helperOption} '${artifactPath}'" + (mode in ["exists", "list"] ? "" : " '${dest}'")
    def netrcPath = "${pipeline.pwd(tmp: true)}/artifactory-netrc-${UUID.randomUUID().toString()}"
    def statusPath = "${pipeline.pwd(tmp: true)}/fetch-status-${UUID.randomUUID().toString()}"
    try {
        trtllm_utils.writeArtifactoryNetrc(netrcPath)
        return pipeline.withEnv([
            "ARTIFACTORY_NETRC=${netrcPath}",
            "ARTIFACTORY_CREDENTIAL_ID=${LLM_ARTIFACTS_CREDENTIALS_ID}",
        ]) {
            if (mode == "properties") {
                // The helper retries transient errors itself.
                return pipeline.sh(label: "Fetch properties of ${artifactPath}", script: command, returnStatus: true)
            }
            // The helper retries transient errors itself, so only FETCH_TRANSFER_FAILED fails the
            // script and lets llmExecStepWithRetry repeat it. Any other status is final: the script
            // records it and succeeds, and the step fails on it below without a retry.
            def script = "status=0; ${command} || status=\$?; " +
                "if [ \"\$status\" -eq ${FETCH_TRANSFER_FAILED} ]; then exit \"\$status\"; fi; " +
                "echo \"\$status\" > '${statusPath}'"
            if (mode == "download-status") {
                try {
                    trtllm_utils.llmExecStepWithRetry(pipeline, label: "Fetch ${artifactPath}", script: script)
                } catch (InterruptedException e) {
                    throw e
                } catch (Exception e) {
                    return FETCH_TRANSFER_FAILED
                }
                return pipeline.readFile(statusPath).trim().toInteger()
            }
            def stdout = trtllm_utils.llmExecStepWithRetry(pipeline, label: "Fetch ${artifactPath}", script: script,
                returnStdout: mode in ["exists", "list"])
            def status = pipeline.readFile(statusPath).trim()
            if (status != "0") {
                pipeline.error("fetch_build_artifact.sh could not read ${artifactPath} (exit status ${status}); " +
                    "its message above says why.")
            }
            if (mode == "list") {
                return stdout
            }
            if (mode == "download") {
                return null
            }
            def location = stdout.trim()
            if (!(location ==~ /\S+ [0-9a-f]{40}/)) {
                pipeline.error("fetchBuildArtifact: unexpected location '${location}' for ${artifactPath}")
            }
            return location
        }
    } finally {
        pipeline.sh(label: "Remove Artifactory netrc", script: "rm -f '${netrcPath}' '${statusPath}'")
    }
}

// Reads artifactPath to dest as fetchBuildArtifact does in "download" or "download-status" mode,
// unless the caller hands over prefetched: the reads that it made earlier with
// prefetchBuildArtifact, as a map from an artifact path to [status: the read helper's exit status,
// file: the local copy when the status is 0]. With a map, nothing is read and no credential is
// bound here: dest is copied from the map's file, and a path that the map lacks counts as
// FETCH_ABSENT. A step may keep other earlier reads in the map under keys that are no artifact
// path, as "Run LLMAPI Test" keeps the directory of its trt-test-db download under the pinned
// requirement, for renderTestDB; nothing here looks those up.
def fetchOrUsePrefetched(pipeline, Map prefetched, String artifactPath, String dest, String mode = "download")
{
    if (prefetched == null) {
        return fetchBuildArtifact(pipeline, artifactPath, dest, mode)
    }
    if (!(mode in ["download", "download-status"])) {
        pipeline.error("fetchOrUsePrefetched: unsupported mode '${mode}'")
    }
    def entry = prefetched[artifactPath.toString()]
    def status = entry == null ? FETCH_ABSENT : entry.status
    if (status == 0) {
        pipeline.sh(label: "Use the earlier read of ${artifactPath}", script: "cp '${entry.file}' '${dest}'")
    }
    if (mode == "download-status") {
        return status
    }
    if (status != 0) {
        pipeline.error("${artifactPath} could not be read earlier in this step " +
            "(fetch_build_artifact.sh exit status ${status}); its message above says why.")
    }
    return null
}

// Tells whether e, a FlowInterruptedException, is the expiry of the caller's own timeout step: one
// of limitMinutes that the caller entered at startMs, a System.currentTimeMillis() value, or null
// when it entered none. The expiry of a timeout step that encloses the caller's carries the same
// cause, so the two are told apart by time: the caller's step cannot expire before its limit has
// passed. From then on, an enclosing step that expires as well counts as the caller's; it still
// fails the steps that run under it a minute after its own expiry.
def ownTimeoutExpired(e, startMs, int limitMinutes)
{
    if (startMs == null || System.currentTimeMillis() - startMs < limitMinutes * 60000L) {
        return false
    }
    return e.causes.any { it.class.simpleName == 'ExceededTimeout' }
}

// Reads artifactPath into dir with the read helper and records the outcome in prefetched, for
// fetchOrUsePrefetched. A read that runs out of timeoutMinutes, when given, or that fails outside
// the helper is recorded as FETCH_TRANSFER_FAILED. An abort propagates, and so does the expiry of
// a timeout that encloses the read.
def prefetchBuildArtifact(pipeline, Map prefetched, String artifactPath, String dir, int timeoutMinutes = 0)
{
    def file = "${dir}/${prefetched.size()}-${artifactPath.tokenize('/').last()}"
    def status = FETCH_TRANSFER_FAILED
    // The time at which the read's timeout step is entered; a read without a limit enters none.
    def startMs = null
    try {
        if (timeoutMinutes > 0) {
            startMs = System.currentTimeMillis()
            pipeline.timeout(time: timeoutMinutes, unit: 'MINUTES') {
                status = fetchBuildArtifact(pipeline, artifactPath, file, "download-status")
            }
        } else {
            status = fetchBuildArtifact(pipeline, artifactPath, file, "download-status")
        }
    } catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e) {
        // Running out of timeoutMinutes is recorded like any failed read; user aborts, upstream
        // pipeline interruptions and the expiry of an enclosing timeout must keep propagating.
        if (!ownTimeoutExpired(e, startMs, timeoutMinutes)) {
            throw e
        }
        pipeline.echo "Reading ${artifactPath} timed out after ${timeoutMinutes} min"
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        pipeline.echo "Reading ${artifactPath} failed (${e.class.simpleName}: ${e.message})"
    }
    prefetched[artifactPath.toString()] = [status: status, file: file]
    return status
}

// Makes the reads that runLLMTestlistOnPlatformImpl makes for stageName's tests besides the
// package, so that a step can make them before code from a wheel runs on the node: the merged
// waives and initial TOT snapshot, the CBTS test-db archive when CBTS narrowed the run, and the
// archives of the stage's earlier attempts when postTag names a retry. Returns them for
// fetchOrUsePrefetched. The tests' trt-test-db is not among them: renderTestDB fails when it is
// given this map without that package, which the step downloads with
// trtllm_utils.downloadFromTensorrtPypi and records in the map under trtTestDbRequirement's
// requirement, as "Run LLMAPI Test" does.
def prefetchTestlistReads(pipeline, String stageName, String postTag, String dir)
{
    def prefetched = [:]
    pipeline.sh "mkdir -p '${dir}'"
    prefetchBuildArtifact(pipeline, prefetched, "${ARTIFACT_PATH}/waive_list/waives.txt", dir)
    if (env.gitlabCommit) {
        prefetchBuildArtifact(pipeline, prefetched,
            "${ARTIFACT_PATH}/waive_list/waives_TOT_initial_${env.gitlabCommit}.txt", dir)
    }
    def cbts = isExtraStage(stageName, testFilter) ? null : testFilter[(CBTS_RESULT)]
    if (cbts != null && cbts.test_db_dir_override && cbts.cbts_test_db_artifact_path) {
        prefetchBuildArtifact(pipeline, prefetched, "${cbts.cbts_test_db_artifact_path}", dir, 10)
    }
    if (testFilter[(REUSE_TEST)] != false) {
        priorAttemptTags(postTag).each { priorTag ->
            prefetchBuildArtifact(pipeline, prefetched,
                "${UPLOAD_PATH}/test-results/results-${stageName}${priorTag}.tar.gz", dir)
        }
    }
    return prefetched
}

def cppTestArtifactPath(String config, String stageName)
{
    if (!stageName.contains("-CPP-") || config != VANILLA_CONFIG) {
        return ""
    }
    return "${ARTIFACT_PATH}/cpp-tests-${BUILD_CONFIGS[config][TARNAME]}"
}

// Which build of <tarName> this stage tests, as the artifact path to read it
// from with fetchBuildArtifact.
//
// Deterministic, not discovered. The pipeline already decided whether the build
// published a BOLTed variant, so there is nothing to probe for: fetch
// bolted-<tarName> and let a missing object fail the stage. A probe-and-fall-back
// shape cannot distinguish "no BOLTed build was published" from "the probe
// itself failed", and both outcomes produce a normal-looking log while the stage
// quietly tests un-BOLTed binaries.
//
// Also asserts the artifact carries the bundle this pipeline pinned. Addressing
// by name proves only that something is there; the property proves it is the
// right something, which is what keeps the tested build and the released wheel
// on one profile set. Absent property means an artifact predating the label:
// reported and allowed rather than failed, as is a property lookup that keeps
// failing. A rejected credential fails the stage.
def boltedTarArtifactPath(pipeline, String config, String tarName)
{
    // Only the SBSA build is BOLTed, so only its tarball has a bolted- variant.
    // Asking for one on any other config would 404 the stage rather than fail
    // honestly, so the arch gate has to match the build's exactly.
    if (!BOLT_TEST_BOLTED_TARBALL || config != LINUX_AARCH64_CONFIG) {
        return "${ARTIFACT_PATH}/${tarName}"
    }
    if (BOLT_PINNED_REF) {
        def propsFile = "${pipeline.pwd(tmp: true)}/bolted-${tarName}.properties.json"
        def propsStatus = fetchBuildArtifact(pipeline, "${ARTIFACT_PATH}/bolted-${tarName}", propsFile, "properties")
        // FETCH_ABSENT: the location has no properties for it. FETCH_TRANSFER_FAILED: the lookup
        // kept failing.
        if (!(propsStatus in [0, FETCH_ABSENT, FETCH_TRANSFER_FAILED])) {
            error("[BOLT] Could not read the properties of bolted-${tarName}: " +
                  "fetch_build_artifact.sh exited ${propsStatus} (see its message above).")
        }
        def got = ""
        if (propsStatus == 0) {
            got = sh(returnStdout: true, script: """
                tr -d ' \\n' < '${propsFile}' \\
                  | sed -n 's/.*"bolt\\.ref":\\["\\([^"]*\\)"\\].*/\\1/p'
                rm -f '${propsFile}'
            """).trim()
        }
        if (got && got != BOLT_PINNED_REF) {
            error("[BOLT] bolted-${tarName} carries bolt.ref=${got}, but this pipeline pinned ${BOLT_PINNED_REF}. " +
                  "Refusing to test a build optimized with a different profile bundle than the release artifacts use.")
        }
        if (propsStatus == FETCH_TRANSFER_FAILED) {
            echo "[BOLT] the bolt.ref lookup for bolted-${tarName} failed (fetch_build_artifact.sh exited ${propsStatus}, see its message above); proceeding on pin ${BOLT_PINNED_REF}"
        } else if (!got) {
            echo "[BOLT] bolted-${tarName} carries no bolt.ref (artifact predates the label); proceeding on pin ${BOLT_PINNED_REF}"
        }
    }
    echo "[BOLT] testing the BOLTed build: bolted-${tarName}"
    return "${ARTIFACT_PATH}/bolted-${tarName}"
}

def toEnrootImageUri(String image) {
    int slashIdx = image.indexOf('/')
    if (slashIdx > 0 && !image.substring(0, slashIdx).contains('#')) {
        return image.substring(0, slashIdx) + '#' + image.substring(slashIdx + 1)
    }
    return image
}

def shouldCopySanityNetrc(pipeline, Map remote, String jobWorkspace) {
    // On frontend failover for a sanity stage, upload this job's netrc only when no
    // Slurm job is recorded yet. scriptSubmit never resubmits a recorded job in place.
    // An infra failure retries in a fresh workspace with its own netrc.
    def netrcCheckScript = "if [ ! -f '${jobWorkspace}/slurm_job_id.txt' ]; then echo copy; else echo skip; fi"
    // tcsh rejects '!' inside single-quoted remote commands, so base64-encode the check.
    def netrcCheckCommand = "echo ${netrcCheckScript.bytes.encodeBase64().toString()} | base64 -d | bash"
    def netrcAction = LocalTimeout.convert("check the sanity Slurm job id") { Utils.exec(
        pipeline,
        script: Utils.sshUserCmd(remote, Utils.bashWrappedRemoteCmd(netrcCheckCommand)),
        returnStdout: true,
        numRetries: 3
    ) }.trim()
    return netrcAction == "copy"
}

def runSanityTestOnSlurm(pipeline, Map opts) {
    def stageName = opts.stageName
    def slurmGpuCount = opts.slurmGpuCount ?: 1
    def makoCpu = opts.k8sArch == "arm64" ? "aarch64" : "x86_64"
    def extraEnv = [
        HF_DATASETS_OFFLINE: env.HF_DATASETS_OFFLINE ?: "1",
        SANITY_MODE: opts.sanityMode,
    ] + (opts.extraEnv ?: [:])
    if (!X86_64_DOCKER_IMAGE) {
        error "Missing x86_64 Slurm dispatcher image for ${stageName}"
    }
    def dispatcherSpec = createKubernetesPodConfig(X86_64_DOCKER_IMAGE, "slurm", "amd64")
    runKubernetesPodWithInfraRetry([singleAttempt: true, slurmDispatcher: true], pipeline, dispatcherSpec, "trt-llm", stageName, { attemptTag, isFinalAttempt, retryContext = null ->
        def resolvedEnv = new LinkedHashMap(extraEnv)
        if (opts.wheelSpec) {
            def wheelName = publishedWheelName(pipeline, opts.wheelSpec.wheelDir, opts.wheelSpec.suffix, opts.wheelSpec.expectedVersion)
            def wheelArtifact = "${opts.wheelSpec.wheelDir}/${wheelName}"
            checkPublishedWheelBolt(pipeline, wheelArtifact, opts.wheelSpec.boltConsume)
            resolvedEnv.SANITY_WHEEL_ARTIFACT_PATH = wheelArtifact
        }
        def sbatchOverrides = [
            containerImage: opts.containerImage,
            useFatSqsh: false,
            withholdNetrcOnFailover: true,
            enrootExtraMounts: opts.enrootExtraMounts ?: [],
            extraEnv: resolvedEnv.findAll { _, v -> v != null && v.toString() != "" },
            makoOverrides: [
                "gpu=${opts.makoGpu}",
                "system_gpu_count=${slurmGpuCount}",
                "cpu=${makoCpu}",
                "linux_distribution_name=ubuntu",
            ],
        ]
        runLLMTestlistOnSlurm(
            pipeline, opts.slurmPlatform, "l0_sanity_check", opts.config, stageName,
            1, 1, slurmGpuCount, 1, true, true, opts.postTag + attemptTag, false, null, sbatchOverrides
        )
    })
}

def runLLMTestlistWithSbatch(pipeline, platform, testList, config=VANILLA_CONFIG, stageName="Undefined", splitId=1, splits=1, gpuCount=1, nodeCount=1, skipInstallWheel=false, String postTag="", boolean useClusterDurations=false, Map placementContext=null, Map retryContext=null, Map sbatchOverrides=[:])
{
    SlurmPartition partition = SlurmConfig.resolvePlatform(platform)
    SlurmCluster cluster = SlurmConfig.clusterConfig[partition.clusterName]
    def targetDockerImage = sbatchOverrides?.containerImage ?: LLM_DOCKER_IMAGE
    boolean useCustomImage = (sbatchOverrides?.containerImage != null && sbatchOverrides.containerImage != LLM_DOCKER_IMAGE)
    boolean allowFatSqsh = (sbatchOverrides?.useFatSqsh != false) && !useCustomImage
    boolean useFatBuilder = allowFatSqsh && cluster.fatBuilderArgs != null
    boolean withholdNetrcOnFailover = (sbatchOverrides?.withholdNetrcOnFailover == true)

    // Record which cluster this attempt ran on so a failed node is remembered
    // against its own cluster (auto: platforms pick a cluster at random per attempt).
    if (placementContext != null) {
        placementContext.lastSlurmClusterName = partition.clusterName
    }

    // Create a unique suffix for the job name
    String customSuffix = "${getShortenedJenkinsInstanceName()}-${env.BUILD_TAG}-${UUID.randomUUID().toString().replaceAll("-", "").substring(0, 6)}".toLowerCase()
    def jobUID = "${cluster.host}-multi_node_test-${customSuffix}"
    def jobWorkspace = "/home/svc_tensorrt/bloom/scripts/${jobUID}"
    def disaggMultiNodeMode = stageName.contains("Disagg-PerfSanity")
    def aggMultiNodeMode = !disaggMultiNodeMode && nodeCount > 1 && stageName.contains("PerfSanity")
    def singleNvlinkDomainMode = stageName.contains("SingleNvlinkDomain")
    // ModelExpress stages run Redis and the ModelExpress server as job steps beside the tests.
    def modelExpress = isModelExpressStage(stageName)
    if (modelExpress && (nodeCount > 1 || disaggMultiNodeMode || aggMultiNodeMode)) {
        error "ModelExpress stages support single-node Slurm jobs only: ${stageName}"
    }
    def infraDryRun = isInfraDryRun()
    if (infraDryRun) {
        testList = INFRA_DRY_RUN_TEST_CONTEXT
        splitId = 1
        splits = 1
    }

    clearTimeoutEvidence(stageName)
    sh "rm -f '${WORKSPACE}/${stageName}/phase_timeline.jsonl'"

    Utils.exec(pipeline, script: "env | sort && pwd && ls -alh")

    // Captured so the finally can suppress this attempt's junit when the failure is
    // a retryable infra failure (a retry follows) -- otherwise a stage that fails
    // an intermediate attempt and passes on retry leaves the build UNSTABLE.
    def caughtStageError = null
    Throwable primaryError = null
    // Rendered test list, kept only when the job runs it unsplit: the TOT waive
    // refresh needs it to prove that every test ran.
    String unsplitTestListLocal = null
    String llmSrcLocal = ""
    // What submitFatBuilderEarly reported. It outlives a frontend failover, which reruns the
    // closure below, so that the rerun does not send a netrc to a builder that already has one.
    def fatEarlySubmit = [result: null]

    try {
        // Run ssh command to start node in desired cluster via SLURM
        withCredentials([
            string(credentialsId: 'TRTLLM_HF_TOKEN', variable: 'HF_TOKEN'),
            string(credentialsId: 'svc_tensorrt-swift-stack-key', variable: 'S3_SECRET_KEY'),
            string(credentialsId: 'github_read_public_only_token', variable: 'GITHUB_CLONE_TOKEN'),
        ]) {
            CloudManager.withSlurmFrontendFailover(pipeline, partition.clusterName, cluster) { remote ->
            def tarName = BUILD_CONFIGS[config][TARNAME]
            def llmTarArtifactPath = boltedTarArtifactPath(pipeline, config, tarName)
            def llmPath = sh (script: "realpath .", returnStdout: true).trim()
            def resourcePathNode = "/tmp"
            def llmSrcNode = "${resourcePathNode}/TensorRT-LLM/src"
            llmSrcLocal = "${llmPath}/TensorRT-LLM/src"
            def scriptRunLocalPath = "${llmSrcLocal}/jenkins/scripts/slurm_run.sh"
            def scriptRunPathNode = "${jobWorkspace}/${jobUID}-slurm_run.sh"
            def scriptInstallLocalPath = "${llmSrcLocal}/jenkins/scripts/slurm_install.sh"
            def scriptInstallPathNode = "${jobWorkspace}/${jobUID}-slurm_install.sh"
            def scriptFatBuildLocalPath = "${llmSrcLocal}/jenkins/scripts/fat_build_inline.sh"
            def scriptFatBuildPathNode = "${jobWorkspace}/${jobUID}-fat_build_inline.sh"
            // Fat builder sbatch wrapper: generated inline by Groovy (not a static file).
            def scriptFatBuildSbatchPathLocal = Utils.createTempLocation(pipeline, "./fat_build_sbatch.sh")
            def scriptFatBuildSbatchPathNode = "${jobWorkspace}/${jobUID}-fat_build_sbatch.sh"
            def scriptBashUtilsLocalPath = "${llmSrcLocal}/jenkins/scripts/bash_utils.sh"
            def scriptBashUtilsPathNode = "${jobWorkspace}/${jobUID}-bash_utils.sh"
            def scriptFetchHelperPathNode = "${jobWorkspace}/${jobUID}-fetch_build_artifact.sh"
            def scriptProfilerEnvLocalPath = "${llmSrcLocal}/jenkins/scripts/slurm_profiler_env.sh"
            def scriptProfilerEnvPathNode = "${jobWorkspace}/${jobUID}-slurm_profiler_env.sh"
            def scriptMxServicesLocalPath = "${llmSrcLocal}/jenkins/scripts/slurm_model_express_services.sh"
            def scriptMxServicesPathNode = "${jobWorkspace}/${jobUID}-slurm_model_express_services.sh"
            // Registry credentials for the ModelExpress service images, kept apart from
            // enrootConfigDirNode, which the srun prologue deletes for a fat sqsh.
            def mxEnrootConfigDirNode = "${jobWorkspace}/mx-enroot-config"
            def testListPathNode = "${jobWorkspace}/${testList}.txt"
            def waivesListPathNode = "${jobWorkspace}/waives.txt"
            def waivesListPathLocal = infraDryRun
                ? "${llmPath}/infra_dry_run_waives.txt"
                : "${llmSrcLocal}/tests/integration/test_lists/waives.txt"
            def slurmJobLogPath = "${jobWorkspace}/job-output.log"
            def scriptLaunchPathLocal = Utils.createTempLocation(pipeline, "./slurm_launch.sh")
            def scriptLaunchPathNode = "${jobWorkspace}/${jobUID}-slurm_launch.sh"
            def scriptPreparePathLocal = Utils.createTempLocation(pipeline, "./prepare_container.sh")
            def scriptPreparePathNode = "${jobWorkspace}/${jobUID}-prepare_container.sh"
            def scriptFatBuildBodyLocalPath = "${llmSrcLocal}/jenkins/scripts/fat_build_sbatch_body.sh"
            def scriptFatBuildBodyPathNode = "${jobWorkspace}/${jobUID}-fat_build_sbatch_body.sh"
            def scriptPrepareBodyLocalPath = "${llmSrcLocal}/jenkins/scripts/prepare_container.sh"
            def scriptPrepareBodyPathNode = "${jobWorkspace}/${jobUID}-prepare_container_body.sh"
            // The fat sqsh builder's own netrc; see deliverFatBuilderNetrc.
            def fatArtifactoryNetrcPathNode = "${jobWorkspace}/fat-artifactory-netrc"
            def scriptSubmitPathLocal = Utils.createTempLocation(pipeline, "./slurm_submit.sh")
            def scriptSubmitPathNode = "${jobWorkspace}/${jobUID}-slurm_submit.sh"
            def sbatchFailureMarker = "[TRTLLM_SBATCH_FINAL_FAILURE]"
            def slurmStateQueryFailureMarker = "[TRTLLM_SLURM_STATE_QUERY_FAILURE]"
            def scriptTrackPathLocal = Utils.createTempLocation(pipeline, "./slurm_track.sh")
            def scriptTrackPathNode = "${jobWorkspace}/${jobUID}-slurm_track.sh"
            def s3SecretKeyPathLocal = Utils.createTempLocation(pipeline, "./s3_secret_key")
            def s3SecretKeyPathNode = "${jobWorkspace}/s3_secret_key"
            // Per-job enroot config (never shared ~/.config/enroot — that races across jobs).
            def enrootConfigDirNode = "${jobWorkspace}/enroot-config"
            // Per-job netrc for the read helper that slurm_install.sh runs. It is not kept in
            // enrootConfigDirNode, which the ENROOT srun prologue deletes before slurm_install.sh runs.
            // The package's slurm_install.sh deletes it once every node of its step has finished
            // downloading the package, before the tests start; a package whose slurm_install.sh has
            // no remove_artifactory_netrc leaves it to cleanUpSlurmResources.
            def artifactoryNetrcPathNode = "${jobWorkspace}/artifactory-netrc"
            def coverageConfigFile = "${jobWorkspace}/.coveragerc"

            // Single-node stages run through run_tests.py (isolation, rerun, merge).
            // Multi-node and PerfSanity stages eval pytestCommand as one pytest session:
            // trtllm-llmapi-launch must wrap a single pytest process on every rank,
            // perf/submit.py derives its per-role commands from pytestCommand, and
            // perf results must not be rerun.
            def useRunTests = nodeCount <= 1 && !stageName.contains("PerfSanity")

            stage("Initialize Test") {
                println("Selected Cluster: ${cluster.name}")
                // Record this attempt's job before anything reaches its workspace, so that the
                // off-pod cleanup removes the workspace even if this pod dies before the job is
                // submitted. The registration after submission adds the job ID to the same
                // entry; an earlier attempt's entry stays for its own cleanup.
                registerSlurmResource(stageName, [clusterName: partition.clusterName, jobUID: jobUID, usedSbatch: true])

                // Download and Unzip Tar File. The node downloads it again itself, with the read
                // helper. The URL that --exists resolves is for the older slurm_install.sh inside a
                // package built before the helper existed, which downloads that URL instead.
                def llmTarfileLocation = ""
                LocalTimeout.run(pipeline, 30, "package download") {
                    llmTarfileLocation = fetchBuildArtifact(pipeline, llmTarArtifactPath, null, "exists")
                    fetchBuildArtifact(pipeline, llmTarArtifactPath, "${llmPath}/${tarName}")
                }
                sh "cd ${llmPath} && tar -zxf ${BUILD_CONFIGS[config][TARNAME]}"
                def llmTarfile = llmTarfileLocation.tokenize(" ")[0]
                // One name for the builder, Prepare Container and the srun prologue.
                def fatSqshPath = ""
                if (allowFatSqsh && (cluster.fatBuilderArgs != null || cluster.containerRuntime.toString() == "ENROOT")) {
                    fatSqshPath = computeFatSqshPath("${cluster.scratchPath}/users/svc_tensorrt/fat_sqsh", llmTarArtifactPath, scriptFatBuildLocalPath).path
                }

                // Image for both the fat sqsh builder and the job launch script below.
                def container = targetDockerImage
                if (cluster.containerRuntime.toString() == "ENROOT") {
                    container = toEnrootImageUri(targetDockerImage)
                }
                // The read helper from the run's commit, which slurm_install.sh and the fat sqsh
                // builder run to download the packaged build.
                def scriptFetchHelperLocalPath = readHelperPath(pipeline)
                def fetchHelperFile = [local: scriptFetchHelperLocalPath, remote: scriptFetchHelperPathNode, mode: "755"]
                // Every other file goes up in one batch at the end of this stage.
                def jobFiles = [
                    [local: scriptProfilerEnvLocalPath, remote: scriptProfilerEnvPathNode, mode: "755", label: "Script for Slurm profiler environment"],
                    [local: scriptRunLocalPath, remote: scriptRunPathNode, mode: "755", label: "Script for Slurm srun job to submit"],
                    [local: scriptInstallLocalPath, remote: scriptInstallPathNode, mode: "755", label: "Script to install TensorRT LLM dependencies"],
                    [local: scriptBashUtilsLocalPath, remote: scriptBashUtilsPathNode, mode: "755", label: "Script for Bash utilities"],
                ]
                if (modelExpress) {
                    jobFiles += [[local: scriptMxServicesLocalPath, remote: scriptMxServicesPathNode, mode: "755", label: "Script for the ModelExpress services"]]
                }
                if (useFatBuilder) {
                    def containerDir = "${cluster.scratchPath}/users/svc_tensorrt/containers"
                    def fatBuildLogPath = SlurmConfig.getOutputFilePath("${cluster.homeDir}/slurm-logs", "${jobUID}-fat_build")
                    def scriptFatBuildSbatchContent = generateFatBuildSbatchScript(
                        fatBuildLogPath: fatBuildLogPath,
                        fatBuilderArgs: cluster.fatBuilderArgs,
                        containerDir: containerDir,
                        container: container,
                        fatSqshPath: fatSqshPath,
                        llmTarArtifactPath: llmTarArtifactPath,
                        fatBuildScriptPathNode: scriptFatBuildPathNode,
                        tarName: tarName,
                        fetchHelperPathNode: scriptFetchHelperPathNode,
                        artifactoryNetrcPathNode: fatArtifactoryNetrcPathNode,
                        fatBuildBodyPathNode: scriptFatBuildBodyPathNode,
                        pipIndexUrl: env.PIP_INDEX_URL
                    )
                    pipeline.writeFile(file: scriptFatBuildSbatchPathLocal, text: scriptFatBuildSbatchContent)
                    // Prepare Container script: submits the CPU fat-sqsh builder job (if needed)
                    // and polls until it completes. Run Pytest starts only after that stage
                    // returns, so the fat sqsh is already on disk when the GPU job starts and the
                    // srunPrologue can reuse it (SKIP_INSTALL=1).
                    def scriptPrepareContent = generateFatPrepareScript(
                        fatSqshPath: fatSqshPath,
                        fatBuildSbatchPathNode: scriptFatBuildSbatchPathNode,
                        fatBuildLogPath: fatBuildLogPath,
                        artifactoryNetrcPathNode: fatArtifactoryNetrcPathNode,
                        prepareBodyPathNode: scriptPrepareBodyPathNode
                    )
                    pipeline.writeFile(file: scriptPreparePathLocal, text: scriptPrepareContent)
                    // The builder's files go up first, so that the builder runs while the rest of
                    // this stage does.
                    def fatBuilderFiles = [
                        fetchHelperFile,
                        [local: scriptFatBuildLocalPath, remote: scriptFatBuildPathNode, mode: "755", label: "Script to build fat sqsh inline"],
                        [local: scriptFatBuildBodyLocalPath, remote: scriptFatBuildBodyPathNode, mode: "755"],
                        [local: scriptPrepareBodyLocalPath, remote: scriptPrepareBodyPathNode, mode: "755"],
                        [local: scriptFatBuildSbatchPathLocal, remote: scriptFatBuildSbatchPathNode, mode: "755", label: "Fat builder sbatch script"],
                        [local: scriptPreparePathLocal, remote: scriptPreparePathNode, mode: "755", label: "Prepare Container script"],
                    ]
                    // The builder's own netrc; see deliverFatBuilderNetrc. A builder that an
                    // earlier run of this closure submitted reads the copy that run sent.
                    def fatNetrcPathLocal = "${pipeline.pwd(tmp: true)}/fat-artifactory-netrc-${UUID.randomUUID().toString()}"
                    try {
                        if (!(fatEarlySubmit.result in ["submitted", "own"])) {
                            trtllm_utils.writeArtifactoryNetrc(fatNetrcPathLocal)
                            fatBuilderFiles += [[local: fatNetrcPathLocal, remote: fatArtifactoryNetrcPathNode, mode: "600"]]
                        }
                        uploadToSlurmWorkspace(pipeline, remote, jobWorkspace, fatBuilderFiles)
                    } finally {
                        sh(label: "Remove Artifactory netrc", script: "rm -f '${fatNetrcPathLocal}'")
                    }
                    fatEarlySubmit.result = submitFatBuilderEarly(pipeline, remote, scriptPreparePathNode, scriptPrepareBodyLocalPath)
                    echo "[Fat sqsh early submit] Result: ${fatEarlySubmit.result ?: 'none; Prepare Container submits the builder'}"
                } else {
                    jobFiles += [fetchHelperFile]
                }

                // Generate Test List and Upload to Frontend Node
                def makoArgs = getMakoArgsFromStageName(stageName, true)
                if (sbatchOverrides?.makoOverrides) {
                    makoArgs += sbatchOverrides.makoOverrides
                }
                // TODO: currently the options will only be processed if the first
                // line is "Mako options:", maybe we can make it more generic, which
                // if the line cannot be split by "=", just ignore that line.
                def makoOptsJson = transformMakoArgsToJson(["Mako options:"] + makoArgs)
                String clusterNameForDurations = useClusterDurations ? partition.clusterName.replaceAll('[^a-zA-Z0-9]', '_') : null
                def testListPathLocal = renderTestDB(pipeline, testList, llmSrcLocal, stageName, makoOptsJson, clusterNameForDurations)
                if (splits.toString() == "1") {
                    unsplitTestListLocal = testListPathLocal
                }
                def cppTestTarArtifactPath = cppTestArtifactPath(config, stageName)
                // Replace the test lists atomically. A retry that reuses a still-active job
                // uploads them again while that job may be reading them via --test-list; an
                // overwrite in place could let it see a partial list and silently run a subset.
                // A rename in the same directory lets a reader see the whole old or new file.
                jobFiles += [[local: testListPathLocal, remote: testListPathNode, mode: "644", atomic: true]]
                if (fileExists("${testListPathLocal}.cbts")) {
                    jobFiles += [[local: "${testListPathLocal}.cbts", remote: "${testListPathNode}.cbts", mode: "644", atomic: true]]
                }

                if (infraDryRun) {
                    sh "mkdir -p ${llmPath} && : > ${waivesListPathLocal}"
                } else {
                    // Download and Merge waives.txt
                    mergeWaivesTxt(pipeline, llmSrcLocal, stageName)

                    // Add passed test list from previous pipeline run to the waives.txt
                    if (testFilter[(REUSE_TEST)] != false) {
                        reusePassedTestResults(pipeline, llmSrcLocal, stageName, waivesListPathLocal, postTag)
                    }
                }

                jobFiles += [[local: waivesListPathLocal, remote: waivesListPathNode, mode: "644"]]

                // Generate .coveragerc: CBTS stages render coveragerc.template; all other stages get an empty rcfile (no coverage).
                if (isCbtsStage(stageName)) {
                    // @TRTLLM_WHEEL_PATH@ stays a placeholder; slurm_run.sh substitutes it on the worker.
                    sh """
                        cp ${llmSrcLocal}/jenkins/scripts/cbts/cbts/coverage/collection/coveragerc.template ./.coveragerc
                        sed -i \\
                            -e 's|@JOB_WORKSPACE@|${jobWorkspace}|g' \\
                            -e 's|@STAGE_NAME@|${stageName}|g' \\
                            ./.coveragerc
                        cat ./.coveragerc
                    """
                } else {
                    sh "touch ./.coveragerc"
                }
                jobFiles += [[local: "${llmPath}/.coveragerc", remote: coverageConfigFile, mode: "644"]]

                String pytestUtil = ""
                if (nodeCount > 1) {
                    pytestUtil = "$llmSrcNode/tensorrt_llm/llmapi/trtllm-llmapi-launch"
                }
                def uploadPath = "${env.JOB_NAME}/${env.BUILD_NUMBER}"

                def clusterDurationsPathNode = ""
                if (useClusterDurations) {
                    def clusterKey = partition.clusterName.replaceAll('[^a-zA-Z0-9]', '_')
                    clusterDurationsPathNode = "${llmSrcNode}/tests/integration/defs/.test_durations_${clusterKey}"
                }
                def extraArgs = []
                if (!useRunTests) {
                    extraArgs += [
                        "--test-list=$testListPathNode",
                        "--splitting-algorithm least_duration",
                        "--splits $splits",
                        "--group $splitId",
                    ]
                    if (clusterDurationsPathNode) {
                        extraArgs += ["--durations-path=${clusterDurationsPathNode}"]
                    }
                    if (fileExists("${testListPathLocal}.cbts")) {
                        extraArgs += ["--cbts-test-list=${testListPathNode}.cbts"]
                    }
                }
                if (ENABLE_UPLOAD_TEST_RESULTS && !testFilter[(DETAILED_LOG)]) {
                    extraArgs += [
                        "--capture=fd",
                        "--s3-upload-path=${uploadPath}/${stageName}",
                        "--s3-upload-mode=deferred",
                    ]
                }
                def pytestCommandParts = getPytestBaseCommandLine(
                    llmSrcNode,
                    stageName,
                    waivesListPathNode,
                    jobWorkspace,
                    "$jobWorkspace/.coveragerc",
                    pytestUtil,
                    extraArgs,
                )
                def infraDryRunTargets = getInfraDryRunPytestTargets(testListPathLocal)
                // run_tests.py takes the targets separately so its --collect-only step is narrowed too.
                def pytestTargets = useRunTests ? infraDryRunTargets.join(" ") : ""
                if (!useRunTests) {
                    pytestCommandParts += infraDryRunTargets
                }
                def pytestCommand = pytestCommandParts.join(" ")
                def failSignaturesList = trtllm_utils.getFailSignaturesList().join(",")

                // Generate Job Launch Script
                def mounts = getMountListForSlurmTest(cluster, true).join(",")
                def extraMounts = (cluster.containerRuntime.toString() == "ENROOT" && sbatchOverrides?.enrootExtraMounts)
                    ? sbatchOverrides.enrootExtraMounts : []
                if (extraMounts) {
                    mounts += "," + extraMounts.join(",")
                }
                // Request one Slurm segment for multi-node disaggregated/aggregated perf-sanity
                // and SingleNvlinkDomain stages; the cluster defines its topology constraints.
                String[] taskArgs = getNodeArgs(nodeCount, gpuCount, disaggMultiNodeMode || aggMultiNodeMode || singleNvlinkDomainMode)
                if (taskArgs == null) {
                    error "Invalid Slurm test stage name is set"
                }
                taskArgs = [
                    *taskArgs,
                ]

                def containerImageArg = container
                def srunPrologue = ""
                if (cluster.containerRuntime.toString() == "ENROOT") {
                    // containerImageArg is resolved at bash runtime via $enrootImagePath,
                    // which srunPrologue sets to the fat sqsh (pre-built) or the digest-named
                    // base sqsh (fallback). Base sqsh is shared across jobs by image digest.
                    containerImageArg = "\${enrootImagePath}"
                    def containerDir = "${cluster.scratchPath}/users/svc_tensorrt/containers"

                    srunPrologue = """
                    export ENROOT_CACHE_PATH='/home/svc_tensorrt/.cache/enroot'

                    # Fat sqsh: pre-built on CPU node; if present, skip all pip installs.
                    # Path pre-computed on Jenkins controller.
                    if [ -f "${fatSqshPath}" ]; then
                        echo "Reusing fat sqsh: ${fatSqshPath} (SKIP_INSTALL=1)"
                        export enrootImagePath="${fatSqshPath}"
                        export SKIP_INSTALL=1
                        touch "${fatSqshPath}" || true
                        # The fat sqsh is a local file, so enroot needs no registry credentials.
                        rm -rf "${enrootConfigDirNode}"
                    else
                        # Fat sqsh not ready; use digest-cached base sqsh + full install.
                        # Job-private enroot config (under jobWorkspace). Avoids racing on
                        # the shared ~/.config/enroot/.credentials across concurrent jobs.
                        export ENROOT_CONFIG_PATH="${enrootConfigDirNode}"
                        cleanup_enroot_config() { rm -rf "\${ENROOT_CONFIG_PATH}"; }
                        trap cleanup_enroot_config EXIT
                        containerDir="$containerDir"
                        mkdir -p "\$containerDir"
                        # If the image URI already contains a manifest digest (@sha256:...) use
                        # it directly for content-addressed caching; otherwise hash the tag
                        # string, which is stable for per-build images but will not detect a
                        # re-pushed mutable tag while the cached .sqsh is kept.
                        if printf '%s' "$container" | grep -q '@sha256:'
                        then
                            imageDigest=\$(printf '%s' "$container" | grep -oP '(?<=@sha256:)[a-f0-9]+')
                        else
                            imageDigest=\$(printf '%s' "$container" | sha256sum | cut -d' ' -f1)
                        fi
                        export enrootImagePath="\$containerDir/container-\${imageDigest}.sqsh"

                        importContainerWithRetries() {
                            local docker_uri=\$1
                            local output_path=\$2
                            local max_attempts=\${3:-3}
                            local delay=\${4:-60}
                            local attempt=1
                            local tmp_path
                            local import_base
                            local import_tmp_dir

                            # Best-effort lock so racing jobs don't all import the same image.
                            exec 9>"\${output_path}.lock" || true
                            flock 9 || true

                            if [ -f "\$output_path" ]
                            then
                                echo "Reusing cached container image: \$output_path"
                                touch "\$output_path" || true
                                flock -u 9 || true
                                return 0
                            fi

                            tmp_path="\${output_path}.\${SLURM_JOB_ID}.tmp"
                            rm -f "\$tmp_path"

                            # enroot import unpacks the image layers under ENROOT_TEMP_PATH. On some MARS Slurm clusters (for example cs-oci-ord),
                            # the prolog of a new job can wrongly chown the directories in the default ENROOT_TEMP_PATH to another user, and an
                            # import running at that time then produces a broken .sqsh. See TRTLLMINF-548.
                            # As a workaround, point ENROOT_TEMP_PATH to a job-private directory under this user's enroot data directory, or under
                            # /tmp when enroot cannot report that directory.
                            import_base=\$(enroot info 2>/dev/null | sed -n 's/^[[:space:]]*ENROOT_DATA_PATH=//p' || true)
                            if [ -z "\$import_base" ] || [ ! -O "\$import_base" ] || [ ! -w "\$import_base" ]
                            then
                                echo "WARNING: no writable per-user ENROOT_DATA_PATH from 'enroot info' ('\$import_base'); importing in /tmp"
                                import_base=/tmp
                            fi
                            # Remove directories left behind by killed imports: ours, last changed more than one day ago (an import takes far less).
                            find "\$import_base" -mindepth 1 -maxdepth 1 -type d -name '.enroot-import.*' -user "\$(id -u)" -mmin +1440 -exec rm -rf {} + 2>/dev/null || true
                            import_tmp_dir=\$(mktemp -d "\$import_base/.enroot-import.XXXXXX")
                            echo "Enroot import temp dir: \$import_tmp_dir"
                            df -hP "\$import_tmp_dir" || true

                            until ENROOT_TEMP_PATH="\$import_tmp_dir" enroot import -o "\$tmp_path" -- "docker://\$docker_uri"
                            do
                                if ((attempt >= max_attempts))
                                then
                                    echo "enroot import failed after \$max_attempts attempts"
                                    rm -f "\$tmp_path"
                                    rm -rf "\$import_tmp_dir"
                                    flock -u 9 || true
                                    return 1
                                fi

                                echo "enroot import failed (attempt \$attempt of \$max_attempts). Retrying in \${delay}s..."
                                rm -f "\$tmp_path"
                                sleep \$delay
                                attempt=\$((attempt + 1))
                            done

                            rm -rf "\$import_tmp_dir"
                            mv -f "\$tmp_path" "\$output_path"
                            flock -u 9 || true
                        }

                        importContainerWithRetries "$container" "\$enrootImagePath"
                        cleanup_enroot_config
                        trap - EXIT
                    fi
                    """.replaceAll("(?m)^\\s*", "")
                }

                // Define environment variables to export
                def envVarNames = [
                    'PIP_INDEX_URL',
                    'FLASHINFER_CUBINS_REPOSITORY',
                    'OPEN_SEARCH_DB_BASE_URL',
                    'OPEN_SEARCH_DB_CREDENTIALS_USR',
                    'OPEN_SEARCH_DB_CREDENTIALS_PSW',
                    'BUILD_ID',
                    'BUILD_URL',
                    'JOB_NAME',
                    'globalVars',
                    'gitlabCommit',
                    'TRTLLM_PERF_SANITY_CHECKPOINT_IO_POLICY',
                    'TRTLLM_CI_RUNTIME_IMAGE'
                ]
                def extraExportMap = sbatchOverrides?.extraEnv ?: [:]
                def containerEnv = 'BASH_ENV'
                if (pytestCommand.contains(FLASHINFER_CCACHE_DEFAULT)) {
                    // The batch shell exports pytestCommand in double quotes. Defer the
                    // default to the test container so its image can opt out of ccache.
                    pytestCommand = pytestCommand.replace(FLASHINFER_CCACHE_DEFAULT,
                                                          escapeShellDoubleQuoted(FLASHINFER_CCACHE_DEFAULT))
                    if (env.TRTLLM_FLASHINFER_CCACHE in ['0', '1']) {
                        envVarNames << 'TRTLLM_FLASHINFER_CCACHE'
                    }
                    // Only an explicit job setting takes precedence over the image.
                    containerEnv += '${TRTLLM_FLASHINFER_CCACHE:+,TRTLLM_FLASHINFER_CCACHE}'
                }
                def srunArgs = [
                    "--container-name=multi_node_test-\${SLURM_JOB_ID}",
                    "--container-image=$containerImageArg",
                    "--container-workdir=$jobWorkspace",
                    "--container-mounts=$mounts",
                    "--no-container-mount-home",
                    // Other CI variables inherit the exported job environment.
                    // BASH_ENV must override the CI image's /etc/bash.bashrc default.
                    // Put any image overrides in one comma-separated --container-env option;
                    // Repeating --container-env forwards only the last value.
                    "--container-env=$containerEnv"
                ]

                def exemptionComment = ""
                if (SlurmConfig.needsIdleGpuExemption(cluster)) {
                    exemptionComment = "--comment='${SlurmConfig.IDLE_GPU_EXEMPTION_PAYLOAD}'"
                }
                def clusterExcludes = placementContext?.excludedSlurmNodeListsByCluster?.get(partition.clusterName)
                if (clusterExcludes) {
                    echo "[INFRA-RETRY] ${stageName}: requesting SLURM retry placement exclusion: ${trtllm_utils.buildSlurmExcludeArg(clusterExcludes)}"
                }
                def submitPartition = SlurmConfig.withSlurmPlacementArgs(pipeline, remote, partition, clusterExcludes)

                def envExportStatements = (
                    envVarNames.collect { varName ->
                        // Original OCI/base reference; derived .sqsh identity is not captured.
                        def value = varName == 'TRTLLM_CI_RUNTIME_IMAGE' ? targetDockerImage : env."${varName}"
                        "export ${varName}=\"${escapeShellDoubleQuoted(value)}\""
                    } + extraExportMap.collect { k, v -> "export ${k}=\"${escapeShellDoubleQuoted(v)}\"" }
                ).join('\n')

                def scriptLaunchPrefix = """#!/bin/bash
                    #SBATCH ${exemptionComment}
                    #SBATCH --output=${slurmJobLogPath}
                    ${taskArgs.collect { "#SBATCH $it" }.join('\n')}
                    #SBATCH ${submitPartition.additionalArgs}
                    ${partition?.time ? "#SBATCH --time=${partition.time}" : "#SBATCH --time=${SlurmConfig.DEFAULT_TIMEOUT_SHORT}"}
                    ${(partition?.name && partition.name != "unspecified") ? "#SBATCH --partition=${partition.name}" : ""}

                    # SBATCH directives must appear before any executable commands.
                    set -xEeuo pipefail
                    trap 'rc=\$?; echo "Error in file \${BASH_SOURCE[0]} on line \$LINENO: \$BASH_COMMAND (exit \$rc)"; exit \$rc' ERR

                    echo "Starting Slurm job \$SLURM_JOB_ID on \$SLURM_NODELIST"
                    export jobWorkspace=$jobWorkspace
                    # Inherited SSH markers can make fresh bash -c processes skip
                    # BASH_ENV and use startup files that re-enable the image profiler.
                    unset SSH_CLIENT SSH2_CLIENT
                    export BASH_ENV="$scriptProfilerEnvPathNode"
                    export tarName=$tarName
                    export llmTarArtifactPath=$llmTarArtifactPath
                    export cppTestTarArtifactPath="$cppTestTarArtifactPath"
                    export ARTIFACTORY_NETRC=$artifactoryNetrcPathNode
                    export ARTIFACTORY_CREDENTIAL_ID=$LLM_ARTIFACTS_CREDENTIALS_ID
                    export llmTarfile=$llmTarfile
                    export llmSrcNode=$llmSrcNode
                    export stageName=$stageName
                    ${infraDryRun ? "export infraDryRun=true" : ""}
                    ${modelExpress ? "export MODEL_EXPRESS_VERSION=${MODEL_EXPRESS_VERSION}" : ""}
                    export resourcePathNode=$resourcePathNode
                    export pytestCommand="$pytestCommand"
                    export coverageConfigFile="$coverageConfigFile"
                    export useRunTests=$useRunTests
                    export testListPathNode="$testListPathNode"
                    export testSplits="$splits"
                    export testGroup="$splitId"
                    export failSignaturesList="$failSignaturesList"
                    export pytestTargets="$pytestTargets"
                    export testDurationsPath="$clusterDurationsPathNode"
                    # Keep xtrace off around the token exports so they are not echoed into the Slurm job log.
                    set +x
                    export HF_TOKEN=$HF_TOKEN
                    export GITHUB_CLONE_TOKEN=$GITHUB_CLONE_TOKEN
                    set -x
                    if [ -f "${s3SecretKeyPathNode}" ]; then
                        set +x
                        export S3_SECRET_KEY="\$(cat "${s3SecretKeyPathNode}")"
                        set -x
                    fi
                    export NVIDIA_IMEX_CHANNELS=\${NVIDIA_IMEX_CHANNELS:-0}
                    export NVIDIA_VISIBLE_DEVICES=\${NVIDIA_VISIBLE_DEVICES:-\$(seq -s, 0 \$((\$(nvidia-smi --query-gpu=count -i 0 --format=csv,noheader)-1)))}
                    # Keep xtrace off here too: the exported pipeline env includes OpenSearch credentials.
                    set +x
                    ${envExportStatements}
                    set -x

                    echo "Env NVIDIA_IMEX_CHANNELS: \$NVIDIA_IMEX_CHANNELS"
                    echo "Env NVIDIA_VISIBLE_DEVICES: \$NVIDIA_VISIBLE_DEVICES"

                    ${srunPrologue}
                """.replaceAll("(?m)^\\s*", "")

                if (!isInfraDryRun() && (disaggMultiNodeMode || aggMultiNodeMode)) {
                    def scriptLaunchPrefixPathLocal = Utils.createTempLocation(pipeline, "./slurm_launch_prefix.sh")
                    def scriptLaunchSrunArgsPathLocal = Utils.createTempLocation(pipeline, "./slurm_srun_args.txt")
                    // The unified submit.py handles both agg and disagg; only the
                    // draft launch script differs between the two paths.
                    def scriptLaunchDraftPathLocal = disaggMultiNodeMode
                        ? "${llmSrcLocal}/jenkins/scripts/perf/disaggregated/slurm_launch_draft.sh"
                        : "${llmSrcLocal}/jenkins/scripts/perf/aggregated/slurm_launch_draft.sh"
                    def scriptSubmitLocalPath = "${llmSrcLocal}/jenkins/scripts/perf/submit.py"

                    srunArgs.removeAll { it == "--mpi=pmi2" || it == "--mpi=pmix" }

                    pipeline.writeFile(file: scriptLaunchPrefixPathLocal, text: scriptLaunchPrefix)
                    pipeline.writeFile(file: scriptLaunchSrunArgsPathLocal, text: srunArgs.join(" "))

                    sh """
                        pip3 install 'pyyaml>=6.0.1,<6.0.3' && \\
                        python3 ${scriptSubmitLocalPath} \\
                        --llm-src ${llmSrcLocal} \\
                        --test-list ${testListPathLocal} \\
                        --draft-launch-sh ${scriptLaunchDraftPathLocal} \\
                        --launch-sh ${scriptLaunchPathLocal} \\
                        --run-sh ${scriptRunPathNode} \\
                        --install-sh ${scriptInstallPathNode} \\
                        --script-prefix ${scriptLaunchPrefixPathLocal} \\
                        --srun-args ${scriptLaunchSrunArgsPathLocal} \\
                        --split-group ${splitId} \\
                        --stage-name ${stageName} \\
                        --cluster-name ${partition.clusterName}
                    """
                } else {
                    if(nodeCount > 1) {
                        srunArgs.add("--mpi=pmix")
                    }

                    // Redis and the ModelExpress server start as srun steps beside the test step.
                    def mxServicesLaunch = ""
                    if (modelExpress) {
                        // The two service steps run with --overlap, so they do not count against the
                        // job's allocation and the test step still gets all of its CPUs, GPUs and
                        // memory. The test step stays a normal step: before Slurm 26.05.3, an
                        // overlapping step can be given one GPU fewer than the job.
                        def mxEnroot = cluster.containerRuntime.toString() == "ENROOT"
                        // enroot addresses an image as host#path.
                        def mxImage = { String image -> mxEnroot ? image.replaceFirst("/", "#") : image }
                        mxServicesLaunch = """
                            export MX_REDIS_IMAGE="${mxImage(MODEL_EXPRESS_REDIS_IMAGE.toString())}"
                            export MX_SERVER_IMAGE="${mxImage(MODEL_EXPRESS_SERVER_IMAGE.toString())}"
                            export MX_SERVICES_ENROOT=${mxEnroot ? 1 : 0}
                            export MX_CONTAINER_DIR="${cluster.scratchPath}/users/svc_tensorrt/containers"
                            export MX_ENROOT_CONFIG_PATH="${mxEnrootConfigDirNode}"
                            source ${scriptMxServicesPathNode}
                            mx_services_start
                        """
                    }
                    def scriptContent = """
                        ${scriptLaunchPrefix}
                        ${mxServicesLaunch}
                        srun --kill-on-bad-exit=1 ${srunArgs.join(" ")} ${scriptRunPathNode}
                    """.replaceAll("(?m)^\\s*", "")
                    pipeline.writeFile(file: scriptLaunchPathLocal, text: scriptContent)
                }

                jobFiles += [[local: scriptLaunchPathLocal, remote: scriptLaunchPathNode, mode: "755", label: "Script for Slurm sbatch job to submit"]]

                def filesToKeepWhenRetry = [
                    scriptRunPathNode,
                    scriptInstallPathNode,
                    scriptFatBuildPathNode,
                    scriptFatBuildSbatchPathNode,
                    scriptFatBuildBodyPathNode,
                    scriptPrepareBodyPathNode,
                    scriptBashUtilsPathNode,
                    scriptFetchHelperPathNode,
                    scriptProfilerEnvPathNode,
                    scriptMxServicesPathNode,
                    artifactoryNetrcPathNode,
                    fatArtifactoryNetrcPathNode,
                    scriptLaunchPathNode,
                    scriptPreparePathNode,
                    scriptSubmitPathNode,
                    scriptTrackPathNode,
                    testListPathNode,
                    waivesListPathNode,
                    coverageConfigFile
                ]
                if (fileExists("${testListPathLocal}.cbts")) {
                    filesToKeepWhenRetry += ["${testListPathNode}.cbts"]
                }
                if (ENABLE_UPLOAD_TEST_RESULTS) {
                    filesToKeepWhenRetry += [
                        s3SecretKeyPathNode
                    ]
                }
                if (cluster.containerRuntime.toString() == "ENROOT") {
                    filesToKeepWhenRetry += [
                        enrootConfigDirNode,
                        mxEnrootConfigDirNode
                    ]
                }
                def findKeepWhenRetryArgs = filesToKeepWhenRetry.collect { " ! -name \"\$(basename \"${it}\")\"" }.join("")

                // A cluster with a fat sqsh builder got its Prepare Container script with the
                // builder's files above.
                if (!useFatBuilder) {
                    pipeline.writeFile(
                        file: scriptPreparePathLocal,
                        text: "#!/bin/bash\nset -euo pipefail\necho 'No fat sqsh builder configured; skipping Prepare Container.'\n"
                    )
                    jobFiles += [[local: scriptPreparePathLocal, remote: scriptPreparePathNode, mode: "755", label: "Prepare Container script"]]
                }

                def scriptSubmit = """#!/bin/bash
                    set -xEeuo pipefail
                    trap 'rc=\$?; echo "Error in file \${BASH_SOURCE[0]} on line \$LINENO: \$BASH_COMMAND (exit \$rc)"; exit \$rc' ERR

                    # Resume monitoring an existing job, including terminal results.
                    if [ -f "${jobWorkspace}/slurm_job_id.txt" ]; then
                        previous_job_id=\$(cat "${jobWorkspace}/slurm_job_id.txt")
                        echo "Found previous Slurm job ID: \${previous_job_id}"
                        previous_state=\$(sacct -j "\${previous_job_id}" --format=State -Pn --allocations 2>/dev/null | head -1 | cut -d'|' -f1 | awk '{print \$1}' || true)
                        if [ -z "\${previous_state}" ]; then
                            previous_state=\$(scontrol show job "\${previous_job_id}" 2>/dev/null | tr ' ' '\\n' | sed -n 's/^JobState=//p' | head -1 || true)
                        fi
                        case "\${previous_state}" in
                            ""|UNKNOWN)
                                echo "${sbatchFailureMarker} ${slurmStateQueryFailureMarker} Cannot determine state for existing Slurm job \${previous_job_id}; refusing resubmission."
                                exit 1
                                ;;
                            *)
                                echo "Reusing existing Slurm job \${previous_job_id} in state \${previous_state}"
                                exit 0
                                ;;
                        esac
                    fi

                    # Clean up workspace: remove all files/dirs not in the keep list
                    find "${jobWorkspace}" -maxdepth 1 -mindepth 1 ${findKeepWhenRetryArgs} -exec rm -rf {} +

                    echo "=== [Run Pytest] Submitting GPU SLURM job: \$(date '+%Y-%m-%d %H:%M:%S') on \$(hostname) ==="
                    # Prepare Container stage has already completed; fat sqsh is ready on disk
                    # (or builder failed, in which case the GPU job falls back to base sqsh).
                    touch ${slurmJobLogPath}
                    # Control-plane failover backoff: during a slurmctld failover the
                    # backup controller rejects submissions with "Slurm backup
                    # controller in standby mode" until it promotes, which takes up to
                    # SlurmctldTimeout (upstream default 120s) plus takeover time. The
                    # rejection is instant and burns no partition walltime, so retrying
                    # it here -- every 30s, up to ~3min, inside this one stage attempt
                    # -- rides out a failover without touching the expensive
                    # stage-level SLURM retry budget. This window is sized to a
                    # failover only, NOT to a cluster-wide controller outage or
                    # maintenance: a standby condition that outlasts it falls through
                    # to the failure classifier, whose PATTERN_CATALOG marks
                    # "standby mode" PERSISTENT so the stage does not keep re-running
                    # against a down controller. Any other sbatch failure still fails
                    # immediately.
                    report_sbatch_failure() {
                        local reason="\$1"
                        local summary
                        summary=\$(printf '%s' "\${sbatch_output}" | tr '\\r\\n' '  ')
                        summary="\${summary:0:3000}"
                        set +x
                        printf '${sbatchFailureMarker} %s: %s\\n' "\${reason}" "\${summary}"
                        set -x
                    }

                    sbatch_max_attempts=6
                    sbatch_attempt=1
                    while true; do
                        # Silence xtrace around the capture and prints: it would re-echo the
                        # multi-line sbatch output in every traced command. Restore it only
                        # if it was on, so a caller that turned it off stays off.
                        case \$- in
                            *x*) xtrace_was_on=1 ;;
                            *)   xtrace_was_on=0 ;;
                        esac
                        { set +x; } 2>/dev/null
                        sbatch_rc=0
                        sbatch_output=\$(${SlurmConfig.withGpuBudget(pipeline, partition.clusterName, "sbatch ${scriptLaunchPathNode}", gpuCount)} 2>&1) || sbatch_rc=\$?
                        printf '%s\\n' "\${sbatch_output}" > "${jobWorkspace}/sbatch_output.txt"
                        if [ "\${xtrace_was_on}" -eq 1 ]; then
                            set -x
                        fi
                        if [ "\${sbatch_rc}" -eq 0 ]; then
                            break
                        fi
                        if [ "\${sbatch_attempt}" -lt "\${sbatch_max_attempts}" ] && printf '%s' "\${sbatch_output}" | grep -qi 'Slurm backup controller in standby mode'; then
                            echo "sbatch rejected by a standby controller (attempt \${sbatch_attempt} of \${sbatch_max_attempts}); retrying in 30s."
                            sbatch_attempt=\$((sbatch_attempt + 1))
                            sleep 30
                            continue
                        fi
                        report_sbatch_failure "exit code \${sbatch_rc}"
                        echo "Error: Slurm job submission failed with exit code \${sbatch_rc}."
                        exit "\${sbatch_rc}"
                    done
                    jobId=\$(printf '%s\\n' "\${sbatch_output}" | awk '/Submitted batch job/ {print \$4; exit}')
                    if [ -z "\$jobId" ]; then
                        report_sbatch_failure "no job ID returned"
                        echo "Error: Slurm job submission failed, no job ID returned."
                        exit 1
                    fi
                    echo "=== [Run Pytest] GPU SLURM job submitted: gpu_job_id=\$jobId time=\$(date '+%Y-%m-%d %H:%M:%S') ==="
                    # Save Slurm job ID for later steps to retrieve
                    echo "\$jobId" > "${jobWorkspace}/slurm_job_id.txt"
                """.replaceAll("(?m)^\\s*", "").trim()

                pipeline.writeFile(file: scriptSubmitPathLocal, text: scriptSubmit)
                jobFiles += [[local: scriptSubmitPathLocal, remote: scriptSubmitPathNode, mode: "755", label: "Script to submit the final Slurm job"]]

                // The secrets exist on this node only for the upload.
                def artifactoryNetrcPathLocal = "${pipeline.pwd(tmp: true)}/artifactory-netrc-${UUID.randomUUID().toString()}"
                def fatNetrcResendPathLocal = "${pipeline.pwd(tmp: true)}/fat-artifactory-netrc-${UUID.randomUUID().toString()}"
                // Unique per stage so parallel stages do not share one @tmp path.
                def credsLocal = Utils.createTempLocation(pipeline, "./enroot_credentials-${stageName}")
                try {
                    // Every job gets the helper's netrc so the read helper on the node can fetch
                    // the package from artifactory.nvidia.com. On frontend failover, non-sanity
                    // jobs re-upload it. Sanity jobs (withholdNetrcOnFailover) upload it only when
                    // no Slurm job is recorded yet, because scriptSubmit never resubmits in place.
                    if (!withholdNetrcOnFailover || shouldCopySanityNetrc(pipeline, remote, jobWorkspace)) {
                        trtllm_utils.writeArtifactoryNetrc(artifactoryNetrcPathLocal)
                        jobFiles += [[local: artifactoryNetrcPathLocal, remote: artifactoryNetrcPathNode, mode: "600"]]
                    }
                    // The early submit deleted the builder's netrc when it found another stage's
                    // builder or could not submit one. Prepare Container may still have to submit
                    // this stage's builder, which needs the netrc.
                    if (useFatBuilder && fatEarlySubmit.result in ["waiting", "failed"]) {
                        trtllm_utils.writeArtifactoryNetrc(fatNetrcResendPathLocal)
                        jobFiles += [[local: fatNetrcResendPathLocal, remote: fatArtifactoryNetrcPathNode, mode: "600"]]
                    }
                    if (ENABLE_UPLOAD_TEST_RESULTS) {
                        pipeline.writeFile(file: s3SecretKeyPathLocal, text: S3_SECRET_KEY)
                        jobFiles += [[local: s3SecretKeyPathLocal, remote: s3SecretKeyPathNode, mode: "600"]]
                    }
                    if (cluster.containerRuntime.toString() == "ENROOT") {
                        withCredentials([usernamePassword(
                            credentialsId: ARTIFACTORY_CREDENTIALS_ID,
                            usernameVariable: 'ARTIFACTORY_USER',
                            passwordVariable: 'ARTIFACTORY_PASSWORD'
                        )]) {
                            withEnv([
                                "ENROOT_CREDS_PATH=${credsLocal}",
                                "ARTIFACTORY_DOCKER_HOST=${ARTIFACTORY_DOCKER_HOST}",
                            ]) {
                                Utils.exec(pipeline, script: '''
                                    set +x
                                    umask 077
                                    cat > "$ENROOT_CREDS_PATH" <<EOF
                                    machine ${ARTIFACTORY_DOCKER_HOST} login ${ARTIFACTORY_USER} password ${ARTIFACTORY_PASSWORD}
                                    EOF
                                '''.replaceAll("\\n\\s*", "\n"))
                            }
                        }
                        jobFiles += [[local: credsLocal, remote: "${enrootConfigDirNode}/.credentials", mode: "600"]]
                        // The credential is valid on ARTIFACTORY_DOCKER_HOST only, and a registry that
                        // rejects the credentials it is sent fails the pull, even one that allows
                        // anonymous pulls. So the ModelExpress service images get it only when one of
                        // them is on that host; enroot pulls the others anonymously.
                        def mxImageHosts = [MODEL_EXPRESS_SERVER_IMAGE, MODEL_EXPRESS_REDIS_IMAGE].collect { it.toString().tokenize("/")[0] }
                        if (modelExpress && ARTIFACTORY_DOCKER_HOST in mxImageHosts) {
                            jobFiles += [[local: credsLocal, remote: "${mxEnrootConfigDirNode}/.credentials", mode: "600"]]
                        }
                    }
                    uploadToSlurmWorkspace(pipeline, remote, jobWorkspace, jobFiles)
                } finally {
                    sh(
                        label: "Remove local secrets",
                        script: "rm -f '${artifactoryNetrcPathLocal}' '${fatNetrcResendPathLocal}' '${s3SecretKeyPathLocal}' '${credsLocal}'"
                    )
                }
            }

            // Submit the CPU fat-sqsh builder job (if configured) and poll until it
            // completes. Non-fatal: any failure here lets the GPU job fall back to base
            // sqsh + full pip install. Runs on every attempt: prepare_container.sh exits
            // immediately if the fat sqsh already exists, and a retry whose attempt 1
            // died before the build still needs one.
            stage("[${stageName}] Prepare Container") {
                try {
                    Utils.exec(
                        pipeline,
                        timeout: false,
                        script: Utils.sshUserCmd(remote, scriptPreparePathNode),
                        numRetries: 3
                    )
                } catch (InterruptedException e) {
                    throw e
                } catch (Exception e) {
                    echo "[Prepare Container] Non-fatal failure: ${e.message}. GPU job will fall back to base sqsh + full install."
                }
            }

            runPytestStage(stageName) {
                // Submit the Slurm job. Submit/metadata/track all run on the one
                // frontend the enclosing withSlurmFrontendFailover pinned, so they
                // share the job workspace (slurm_job_id.txt, scripts) on that login
                // node; a frontend disconnect fails the whole closure over to a fresh
                // frontend as a unit (the submit script reuses an active job).
                try {
                    Utils.exec(
                        pipeline,
                        timeout: false,
                        script: Utils.sshUserCmd(remote, scriptSubmitPathNode),
                        numRetries: 3
                    )
                } catch (InterruptedException e) {
                    throw e
                } catch (Exception submitEx) {
                    // The step log contains set -x command text, including catalog
                    // signatures used by the submit script itself. Prefer the bounded
                    // final-failure line so only the actual final sbatch output is
                    // classified; let the outer retry boundary scan the whole step log
                    // only if no marker exists.
                    def diagnosticEvidence = FailureEvidenceCollector.collectOriginatingStepEvidence(
                        pipeline,
                        submitEx,
                        [
                            [id: "slurm-state-query-failure", anyOf: [slurmStateQueryFailureMarker]],
                            [id: "slurm-sbatch-final-failure", anyOf: [sbatchFailureMarker]],
                        ]
                    )
                    if (diagnosticEvidence.collectionStatus == "MATCHED") {
                        if (diagnosticEvidence.matchedQueryId == "slurm-state-query-failure") {
                            throw new InfraFailure(
                                diagnosticEvidence.matchedMessage, submitEx,
                                InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-state-query-failure>")
                        }
                        throw FailureClassifier.classify(submitEx, InfraFailure.SLURM, diagnosticEvidence)
                    }
                    throw submitEx
                }

                def slurmMetadata = captureSlurmWorkspaceMetadata(pipeline, remote, jobWorkspace, placementContext, stageName)
                def slurmJobId = slurmMetadata.slurmJobId
                if (!slurmJobId) {
                    // `|| true` so a missing file (submission never wrote it) yields
                    // an empty string and reaches the typed throw below, instead of a
                    // generic "script returned exit code 1" the classifier can't act on.
                    slurmJobId = LocalTimeout.convert("read the SLURM job id") { Utils.exec(
                        pipeline,
                        script: Utils.sshUserCmd(remote, "\"cat ${jobWorkspace}/slurm_job_id.txt 2>/dev/null || true\""),
                        returnStdout: true,
                        numRetries: 3
                    ) }.trim()
                    recordSlurmPlacementContext(placementContext, slurmJobId, null, stageName)
                }
                if (!isValidSlurmJobId(slurmJobId)) {
                    // The job never entered the SLURM queue (sbatch failed or the ID
                    // was never captured), so nothing ran on any node: retryable
                    // infra by construction, and node-avoidance has nothing to avoid.
                    throw new InfraFailure(
                        "SLURM job submission for ${stageName} produced no usable job ID " +
                        "(slurm_job_id.txt missing, empty, or non-numeric in ${jobWorkspace}); " +
                        "the job never entered the queue.",
                        null, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-submit-no-jobid>")
                }
                Utils.exec(pipeline, script: "echo Slurm job ID: ${slurmJobId}")
                // Record the live SLURM job so a dispatcher-pod death can be reconciled
                // off-pod (the in-pod cleanup can't reach the login node once the pod is
                // gone). Deregistered when cleanup actually runs.
                registerSlurmResource(stageName, [clusterName: partition.clusterName, jobUID: jobUID, slurmJobId: slurmJobId, usedSbatch: true])

                def fullOutputLink = trtllm_utils.llmArtifactsBrowseUrl("aws",
                    "${UPLOAD_PATH}/test-results/results-${stageName}${postTag}.tar.gz")
                def scriptTrack = """#!/bin/bash
                    set -xEeuo pipefail
                    trap 'rc=\$?; echo "Error in file \${BASH_SOURCE[0]} on line \$LINENO: \$BASH_COMMAND (exit \$rc)"; exit \$rc' ERR

                    jobId=${slurmJobId}
                    echo "=== [Run Pytest] Tracking GPU SLURM job_id=\$jobId START: \$(date '+%Y-%m-%d %H:%M:%S') ==="
                    tail -n +1 -F -- "${slurmJobLogPath}" &
                    tailPid=\$!

                    noLogTimeoutSecs=7200
                    lastLogSize=-1
                    lastLogChangeEpoch=\$(date +%s)

                    # Wait until Slurm job is done
                    while true; do
                        # Use --allocations to ensure we match the exact job ID and not job steps (like 123.batch, 123.0)
                        # Tolerate transient sacct failures (e.g. slurmdbd unreachable) so the tracker survives controller blips.
                        if ! STATUS=\$(sacct -j \$jobId --format=State -Pn --allocations 2>&1); then
                            echo "Warning: sacct failed for job \$jobId: \$STATUS"
                            sleep 60
                            continue
                        fi

                        if [[ -z \$STATUS || \$STATUS == "RUNNING" || \$STATUS == "PENDING" || \$STATUS == "CONFIGURING" ]]; then
                            echo "Slurm job \$jobId state: \${STATUS:-UNKNOWN}"
                            if [[ \$STATUS == "RUNNING" ]]; then
                                currentLogSize=0
                                if [ -f "${slurmJobLogPath}" ]; then
                                    currentLogSize=\$(stat -c %s "${slurmJobLogPath}" 2>/dev/null || echo 0)
                                fi
                                nowEpoch=\$(date +%s)
                                if [ "\$currentLogSize" != "\$lastLogSize" ]; then
                                    lastLogSize=\$currentLogSize
                                    lastLogChangeEpoch=\$nowEpoch
                                else
                                    staleSecs=\$((nowEpoch - lastLogChangeEpoch))
                                    if [ "\$staleSecs" -ge "\$noLogTimeoutSecs" ]; then
                                        echo "Warning: no new log output for \${staleSecs}s (>= \${noLogTimeoutSecs}s), job \$jobId is likely stuck/timed out. Cancelling it."
                                        scancel \$jobId || true
                                    fi
                                fi
                            fi
                            sleep 300
                        else
                            echo "Slurm job \$jobId finished with state: \$STATUS"
                            break
                        fi
                    done

                    # A failed job can reach a terminal accounting state before
                    # its final output is visible on the login node's shared FS.
                    if [[ \$STATUS != "COMPLETED" ]]; then
                        sleep 15
                    fi

                    # Stop and reap the log follower. It may have already exited
                    # when the remote log stream closes; that is not a test failure.
                    kill \$tailPid 2>/dev/null || true
                    wait \$tailPid 2>/dev/null || true

                    # Wait briefly to ensure accounting is consistent
                    sleep 10

                    # Get exit code (STATUS is already known from loop break)
                    # Retry for exit code if missing
                    for i in {1..3}; do
                        # Use awk to parse exit code from format like "0:0"
                        EXIT_CODE=\$(sacct -j \$jobId --format=ExitCode -Pn --allocations | awk -F: '{print \$1}')

                        if [ -n "\$EXIT_CODE" ]; then
                            break
                        fi
                        echo "Waiting for sacct exit code to update... attempt \$i"
                        sleep 10
                    done

                    if [ -z "\$EXIT_CODE" ]; then
                        echo "Error: Failed to get exit code from sacct after retries, defaulting to 1."
                        EXIT_CODE=1
                    fi

                    # We already have valid STATUS from the loop that caused the break
                    NODE_LIST=""
                    if [ -s "${jobWorkspace}/slurm_node_list.txt" ]; then
                        NODE_LIST=\$(awk 'NF { print; exit }' "${jobWorkspace}/slurm_node_list.txt" || true)
                    fi
                    if [ -z "\$NODE_LIST" ]; then
                        NODE_LIST=\$(sacct -j \$jobId --format=NodeList -Pn --allocations 2>/dev/null | head -1 || true)
                    fi
                    echo "Slurm job \$jobId nodelist: \${NODE_LIST:-UNKNOWN}"
                    printf '%s\n' "\$NODE_LIST" > "${jobWorkspace}/slurm_node_list.txt"

                    echo "=== [Run Pytest] Tracking GPU SLURM job_id=\$jobId END: \$(date '+%Y-%m-%d %H:%M:%S') node=\${NODE_LIST:-UNKNOWN} status=\$STATUS exit_code=\$EXIT_CODE ==="
                    # Record the verdict and always exit 0: a re-run can't change a
                    # terminal state, so numRetries should only fire on transport loss.
                    printf '%s|%s\n' "\$STATUS" "\$EXIT_CODE" > "${jobWorkspace}/slurm_job_result.txt"
                    if [[ "\$STATUS" == "COMPLETED" && \$EXIT_CODE -eq 0 ]]; then
                        echo "Pytest succeed in Slurm job \$jobId"
                    else
                        echo "Pytest failed in Slurm job \$jobId"
                        echo "Full test output (logs not shown above) is uploaded after stage teardown to:"
                        echo "  ${fullOutputLink}"
                    fi
                    echo "Status: \$STATUS | Exit_code \$EXIT_CODE"
                    exit 0
                """.replaceAll("(?m)^\\s*", "").trim()

                pipeline.writeFile(file: scriptTrackPathLocal, text: scriptTrack)
                Utils.exec(pipeline, script: "echo \"Script to track Slurm job and pull the log: \" && cat ${scriptTrackPathLocal}")
                Utils.copyFileToRemoteHost(
                    pipeline,
                    remote,
                    scriptTrackPathLocal,
                    scriptTrackPathNode,
                    true
                )

                // Monitor the job. The track script always exits 0 once it records a
                // verdict, so a re-run can't change a terminal state. A frontend lost
                // mid-monitor is recovered by the enclosing withSlurmFrontendFailover
                // -- it fails the closure over to another frontend and the submit guard
                // reuses the existing job -- so the monitor needs no same-frontend
                // retries of its own.
                // The job is tracked in the foreground of one step and the checkpoint
                // watcher runs in its background, so that Blue Ocean draws the stage as
                // one box. Every PROGRESS_UPLOAD_INTERVAL_SEC, the watcher copies the
                // job's results back when the remote results.xml's mtime has advanced and
                // uploads them as a checkpoint.
                def remoteWorkspaceTrk = "/home/svc_tensorrt/bloom/scripts/${jobUID}"
                // Keep the long-lived track session off the ControlMaster socket so it
                // does not share fate with short ssh/scp calls or checkpoint polling.
                def trackCmd = Utils.sshUserCmd(remote, scriptTrackPathNode, CloudManager.SLURM_SSH_NO_MUX_OPTIONS)
                // Stat on the compute node via srun --overlap to bypass the login
                // node's NFS attribute cache.  The login node's NFS client can cache
                // a stale directory view for up to acdirmax seconds after the compute
                // node creates results.xml; running stat directly on the node that
                // wrote the file avoids this cross-client visibility window entirely.
                // After the mtime check confirms a change, sshRefreshCacheCmd primes
                // the login node's NFS cache before the SCP step reads the file.
                // Some clusters' srun cli_filter plugin rejects any job step that
                // doesn't carry -A <account> (e.g. "You must specify an account"),
                // so this overlap step needs the same account the sbatch submission
                // used, pulled out of partition.additionalArgs.
                def slurmAccountMatch = (partition.additionalArgs =~ /(?:^|\s)-A\s+(\S+)/)
                def srunAccountArg = slurmAccountMatch.find() ? "-A ${slurmAccountMatch.group(1)} " : ""
                def sshStatCmd = Utils.sshUserCmd(remote, "\"srun --overlap ${srunAccountArg}--quiet --jobid='${slurmJobId}' --ntasks=1 stat -c %Y '${remoteWorkspaceTrk}/results.xml' || echo 0\"")
                def scpXmlCmd = scpFromRemoteCmd(remote, "${remoteWorkspaceTrk}/*results*.xml", "${stageName}/")
                // Written only when the final copy of the result XMLs succeeds.
                def finalXmlMarker = "${stageName}/.final-xml-copied"
                def scpUnfinishedCmd = scpFromRemoteCmd(remote, "${remoteWorkspaceTrk}/unfinished_test.txt", "${stageName}/")
                // run_tests.py's merged rerun report; results*.xml above does not match it.
                def scpRerunReportCmd = scpFromRemoteCmd(remote, "${remoteWorkspaceTrk}/rerun_results.xml", "${stageName}/")
                def scpPhaseTimelineCmd = scpFromRemoteCmd(remote, "${remoteWorkspaceTrk}/phase_timeline.jsonl", "${stageName}/")
                def scpCollectionCmd = useRunTests ? scpFromRemoteCmd(remote, "${remoteWorkspaceTrk}/collection", "${stageName}/") : ":"
                def sshRefreshCacheCmd = Utils.sshUserCmd(remote, "\"ls '${remoteWorkspaceTrk}/' > /dev/null 2>&1; ls -la '${remoteWorkspaceTrk}/results.xml' > /dev/null 2>&1 || true\"")
                def sshListPerfCmd = Utils.sshUserCmd(remote, "\"find '${remoteWorkspaceTrk}' -maxdepth 1 -type d \\( -name 'aggr*' -o -name 'disagg*' -o -name 'model_express*' \\) -print 2>/dev/null || true\"")
                def scpPerfTemplate = scpFromRemoteCmd(remote, "PERF_FOLDER_PLACEHOLDER", "${stageName}/")
                def timeoutLogCmd = Utils.sshUserCmd(remote, Utils.bashWrappedRemoteCmd(
                    "grep -aF -e 'TRTLLM_PYTEST_TIMEOUT ' -e 'TRTLLM_PYTEST_ATTEMPT ' -- '${slurmJobLogPath}' || true"))
                def watcher = prepareCheckpointWatcher(pipeline, stageName, postTag)
                try {
                    withEnv(watcher.env + [
                        "SLURM_SSH_STAT_CMD=${sshStatCmd}",
                        "SLURM_SSH_REFRESH_CACHE_CMD=${sshRefreshCacheCmd}",
                        "SLURM_SCP_XML_CMD=${scpXmlCmd}",
                        "SLURM_SCP_UNFINISHED_CMD=${scpUnfinishedCmd}",
                        "SLURM_SSH_LIST_PERF_CMD=${sshListPerfCmd}",
                        "SLURM_SCP_PERF_TEMPLATE=${scpPerfTemplate}",
                        "PROGRESS_MTIME_FILE=${WORKSPACE}/.progress-mtime-${stageName}${postTag}",
                        "TIMEOUT_XML_SCRIPT=${llmSrcLocal}/jenkins/scripts/generate_timeout_xml.py",
                        "PROGRESS_DONE_FILE=${WORKSPACE}/.pytest-done-${stageName}",
                        "PROGRESS_STOP_FILE=${WORKSPACE}/.checkpoint-stop-${stageName}",
                        "LABEL_PREFIX=sbatch checkpoint",
                        "FINAL_LABEL=sbatch final snapshot",
                        "SNAPSHOT_REQUIRES=${WORKSPACE}/${stageName}/results.xml",
                        "FINAL_REQUIRES=${WORKSPACE}/${stageName}/results.xml",
                    ]) {
                        sh """#!/bin/bash
                            set +e
                            rm -f "\$PROGRESS_DONE_FILE" "\$PROGRESS_STOP_FILE" "\$PROGRESS_STOP_FILE.busy"
                            bash '${llmSrcLocal}/jenkins/scripts/progress_upload_watcher.sh' &
                            WATCHER_PID=\$!
                            ${checkpointNetrcWait(watcher.netrcDir)}
                            # Retry the track up to 3 times on failure.
                            attempt=0
                            rc=1
                            while [ \$attempt -lt 3 ]; do
                                ${trackCmd}
                                rc=\$?
                                [ \$rc -eq 0 ] && break
                                attempt=\$((attempt+1))
                                [ \$attempt -lt 3 ] && echo "Track failed (rc=\$rc), retry \$attempt/3" && sleep 30
                            done
                            # Once the job has ended, copy back its last results, unfinished_test.txt,
                            # and perf folders for the final snapshot. The watcher first finishes any
                            # checkpoint under way and then starts no other, so that the copy and a
                            # checkpoint never write the results at the same time. The copies are
                            # best-effort, and each logs its own failure. If the stop file cannot
                            # be created, the watcher cannot be asked to pause, so a signal ends
                            # it here: its final snapshot then comes before the copies. A watcher
                            # that cannot remove the mark of its checkpoint ends on its own, and
                            # takes no final snapshot beside the copies either. A final snapshot
                            # from before the copies has no timeout results.
                            watcher_ended=0
                            if touch "\$PROGRESS_STOP_FILE"; then
                                while [ -e "\$PROGRESS_STOP_FILE.busy" ] && kill -0 \$WATCHER_PID 2>/dev/null; do
                                    sleep 1
                                done
                                if ! kill -0 \$WATCHER_PID 2>/dev/null; then
                                    wait \$WATCHER_PID
                                    watcher_ended=1
                                fi
                            else
                                kill -s USR1 \$WATCHER_PID 2>/dev/null
                                wait \$WATCHER_PID
                                watcher_ended=1
                            fi
                            mkdir -p '${WORKSPACE}/${stageName}'
                            # Discard isolation XMLs already merged by run_tests.py; fetch any unmerged ones below.
                            rm -f '${WORKSPACE}/${stageName}'/results_isolated_*.xml
                            ${scpCollectionCmd} || echo "[PROGRESS-UPLOAD] ${stageName}: no collection logs to fetch"
                            ${scpRerunReportCmd} || echo "[PROGRESS-UPLOAD] ${stageName}: no rerun report to fetch"
                            ${scpPhaseTimelineCmd} || echo "[PROGRESS-UPLOAD] ${stageName}: no phase_timeline.jsonl to fetch"
                            ${sshRefreshCacheCmd}
                            rm -f '${finalXmlMarker}'
                            for _attempt in 1 2 3; do
                                ${scpXmlCmd} && { touch '${finalXmlMarker}'; break; }
                                [ \$_attempt -lt 3 ] && echo "[PROGRESS-UPLOAD] ${stageName}: scp xml failed, retry \$_attempt/3" && sleep 10
                            done || true
                            _unfinished_ok=0
                            for _attempt in 1 2 3; do
                                ${scpUnfinishedCmd} && { _unfinished_ok=1; break; }
                                echo "[PROGRESS-UPLOAD] ${stageName}: scp unfinished failed (attempt \$_attempt/3)"
                                [ \$_attempt -lt 3 ] && sleep 10
                            done
                            [ "\$_unfinished_ok" -eq 0 ] && echo "[PROGRESS-UPLOAD] ${stageName}: scp unfinished not available, skipping"
                            SCP_PERF_TMPL='${scpPerfTemplate}'
                            while IFS= read -r perf_folder; do
                                [ -z "\$perf_folder" ] && continue
                                _perf_ok=0
                                for _attempt in 1 2 3; do
                                    eval "\${SCP_PERF_TMPL//PERF_FOLDER_PLACEHOLDER/\$perf_folder}" && { _perf_ok=1; break; }
                                    echo "[PROGRESS-UPLOAD] ${stageName}: scp perf \$perf_folder failed (attempt \$_attempt/3)"
                                    [ \$_attempt -lt 3 ] && sleep 10
                                done
                                [ "\$_perf_ok" -eq 0 ] && echo "[PROGRESS-UPLOAD] ${stageName}: scp perf \$perf_folder failed after 3 attempts"
                            done < <(eval '${sshListPerfCmd}' 2>/dev/null || true)
                            # Give the final snapshot this job's timeout markers.
                            [ -f "\$TIMEOUT_EVIDENCE_FILE" ] && ${timeoutLogCmd} >> "\$TIMEOUT_EVIDENCE_FILE"
                            # A signal stands in for a done file that cannot be created. A watcher
                            # that ended above gets no signal: its PID may belong to another
                            # process by now. The step has waited for it already.
                            if [ "\$watcher_ended" -eq 0 ]; then
                                touch "\$PROGRESS_DONE_FILE" || kill -s USR1 \$WATCHER_PID 2>/dev/null
                                wait \$WATCHER_PID
                            fi
                            exit \$rc
                        """
                    }
                } finally {
                    removeCheckpointNetrc(pipeline, watcher.netrcDir)
                }

                // Verdict: "<STATE>|<EXIT_CODE>"; success is COMPLETED + exit 0.
                // STATE may contain spaces.
                def jobResult = readSlurmWorkspaceFile(pipeline, remote, "${jobWorkspace}/slurm_job_result.txt", stageName, 3)
                def resultFields = jobResult ? jobResult.tokenize('|') : []
                def jobState = resultFields ? resultFields[0]?.tokenize(' ')?.getAt(0) : null
                def jobExit = resultFields.size() > 1 ? resultFields[1] : null
                if (jobState != "COMPLETED" || jobExit != "0") {
                    // Verdict unreadable: fall back to an authoritative sacct query.
                    def slurmState = jobState ?: querySlurmJobState(pipeline, cluster, partition.clusterName, slurmJobId)
                    // ... and re-confirm success, so a transient read blip on a job
                    // that actually passed doesn't fail the stage.
                    if (jobState == null && slurmState == "COMPLETED") {
                        requireFinalSlurmResults(stageName, finalXmlMarker)
                        echo "[INFRA-RETRY] ${stageName}: verdict unreadable but sacct reports COMPLETED for ${slurmJobId}; treating as success."
                        return
                    }
                    // Verdict unreadable but the job is still alive: a transport blip
                    // dropped the monitor while the job kept running, so this is infra,
                    // not a test failure.
                    if (isNonTerminalSlurmState(slurmState)) {
                        throw new InfraFailure(
                            "SLURM job ${slurmJobId} for ${stageName} is still in non-terminal state ${slurmState}; " +
                            "the monitor lost contact while the job was alive (transient infra), so this is not a " +
                            "test failure.",
                            null, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-job-still-running>")
                    }

                    // The terminal job log contains structured timeout records
                    // from every Slurm rank. The XML generator later joins them
                    // to the final unfinished_test.txt nodeids.
                    collectSlurmTimeoutEvidence(pipeline, remote, slurmJobLogPath, stageName)
                    try {
                        generateTimeoutTestResultXml(pipeline, stageName)
                    } catch (InterruptedException interruptedError) {
                        throw interruptedError
                    } catch (Exception generationError) {
                        echo "Ignorable warning: could not generate timeout XML for ${stageName}: " +
                            generationError.message
                    }

                    // TIMEOUT is a walltime kill -- typed UserFailure so neither
                    // retry layer re-runs a job that would just time out again.
                    if (slurmState == "TIMEOUT") {
                        throw new UserFailure(
                            "SLURM job ${slurmJobId} for ${stageName} ended in state TIMEOUT " +
                            "(hit partition walltime ${partition?.time}min); not retrying.",
                            null)
                    }
                    def jobFailure = new Exception(
                        "SLURM job ${slurmJobId} for ${stageName} failed with state=" +
                        "${slurmState ?: 'unknown'}, exit=${jobExit ?: 'unknown'}")
                    def evidence = collectSlurmJobLogEvidence(
                        pipeline,
                        remote,
                        slurmJobLogPath,
                    )
                    def classified = FailureClassifier.classify(jobFailure, InfraFailure.SLURM, evidence)
                    if (classified instanceof InfraFailure) {
                        def classificationSource = evidence.collectionStatus == "MATCHED" ? "job log" : "job state"
                        echo "[INFRA-RETRY] ${stageName}: SLURM ${classificationSource} matched " +
                            "${classified.detectedPattern}: " +
                            classified.message
                        throw classified
                    }
                    // Require the actual selected lists to detect unexecuted tests, plus
                    // single-task/no-perf-failure evidence from slurm_run.sh.
                    // Direct pytest jobs use the unsplit rendered list.
                    def testFailureExits = useRunTests ? ["1", "4"] : ["1"]
                    if (slurmState == "FAILED" && jobExit in testFailureExits && !infraDryRun && unsplitTestListLocal) {
                        def eligiblePath = "${WORKSPACE}/${stageName}/tot_waive_eligible.txt"
                        int copied = Utils.exec(pipeline,
                            script: scpFromRemoteCmd(remote, "${jobWorkspace}/tot_waive_eligible.txt", eligiblePath),
                            returnStatus: true, retryOnFail: false)
                        def expectedTestLists = [unsplitTestListLocal]
                        if (copied == 0 && useRunTests) {
                            expectedTestLists = ["regular", "isolate"].collect { kind ->
                                def localList = "${WORKSPACE}/${stageName}/waive_${kind}.txt"
                                copied += Utils.exec(pipeline,
                                    script: scpFromRemoteCmd(remote, "${jobWorkspace}/${testList}_${kind}.txt", localList),
                                    returnStatus: true, retryOnFail: false)
                                return localList
                            }
                        }
                        if (copied == 0) {
                            catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
                                throw jobFailure
                            }
                            generateTimeoutTestResultXml(pipeline, stageName)
                            if (refreshFailedTestWaives(llmSrcLocal, stageName, [
                                smVersionFile: eligiblePath,
                                expectedTestLists: expectedTestLists,
                            ])) {
                                return
                            }
                        }
                    }
                    echo "[INFRA-RETRY] ${stageName}: SLURM job ${slurmJobId} state=${slurmState ?: 'unknown'}, exit=${jobExit ?: 'unknown'}; deferring to classifier."
                    throw jobFailure
                }
                requireFinalSlurmResults(stageName, finalXmlMarker)
            }
            echo "Finished test stage execution."
            }  // end CloudManager.withSlurmFrontendFailover
        }  // end withCredentials
    } catch (InterruptedException e) {
        primaryError = e
        throw e
    } catch (Exception e) {
        primaryError = e
        caughtStageError = e
        throw e
    } finally {
        preservePrimaryFailure(primaryError) {
        // Resource cleanup must run even if metadata capture or result upload is interrupted.
        try {
            captureSlurmJobNodeList(pipeline, cluster, partition.clusterName, placementContext?.slurmJobId ?: null, placementContext, stageName, jobWorkspace)
            // Suppress this attempt's junit when a retry is still planned (a retryable
            // infra failure with budget), so a retried-and-passed stage doesn't leave
            // the build UNSTABLE from an intermediate attempt's results. A genuine test
            // failure classifies as UserFailure -> not suppressed -> reported.
            boolean suppressTestReporting = (caughtStageError != null && retryContext != null) &&
                retryContextAllowsRetry(pipeline, retryContext, caughtStageError, false)
            uploadPhaseTimeline(llmSrcLocal, "${WORKSPACE}/${stageName}/phase_timeline.jsonl", stageName, "sbatch", postTag, [
                "PHASE_TIMELINE_CLUSTER=${partition.clusterName ?: ''}",
                "PHASE_TIMELINE_LOGIN_HOST=${cluster?.host ?: ''}",
                "PHASE_TIMELINE_SLURM_JOB_ID=${placementContext?.slurmJobId ?: ''}",
            ])
            uploadResults(pipeline, cluster, partition.clusterName, jobUID, stageName, postTag, suppressTestReporting)
        } finally {
            try {
                stage("Clean Up Slurm Resource") {
                    // A pending stage failure should be reported promptly. Otherwise,
                    // retry transient cleanup failures before leaving recovery to the sweep.
                    int cleanupAttempts = primaryError == null ? 3 : 1
                    retry(cleanupAttempts) {
                        try {
                            cleanUpSlurmResources(pipeline, cluster, partition.clusterName, jobUID)
                        } catch (InterruptedException e) {
                            throw e
                        } catch (Exception e) {
                            // Keep the cleanup failure typed
                            // so its cause and scope survive if all attempts fail; the outer
                            // preservePrimaryFailure then retains any original stage failure.
                            throw new InfraFailure(
                                "Error during clean up SLURM resources: ${e.getMessage()}.",
                                e, InfraFailure.TRANSIENT, InfraFailure.SLURM, "<typed:slurm-cleanup-failure>")
                        }
                    }
                }
                // Reaching here means cleanup succeeded within its retry budget. If all
                // attempts fail, the throw skips deregistration and leaves the entry for sweep.
                deregisterSlurmResource(stageName, jobUID)
            } finally {
                clearTimeoutEvidence(stageName)
            }
        }
        }
    }
}

// Preserve the original split when explicit shards can run alongside CBTS siblings.
def preserveCbtsShardScope() {
    return testFilter[(TEST_STAGE_LIST)] != null || testFilter[(EXTRA_STAGE_LIST)] != null
}

// Keep config tuples shared with the stage closures so splits can be resized
// after command-stage selection, without moving work outside the selected scope.
@Field
def cbtsStageConfigs = [:]

// Rename narrowed stages for reuse safety; defer split sizing until scope is known.
def cbtsResizeSplits(configs) {
    def cbts = testFilter[(CBTS_RESULT)]
    if (cbts == null || !cbts.cbts_test_db_artifact_path) {
        return configs
    }
    def kByStage = cbts.affected_stage_split_counts ?: [:]
    return configs.collectEntries { key, values ->
        if (!kByStage.containsKey(key) || isExtraStage(key, testFilter)) {
            return [(key): values]
        }
        def stageName = key + CBTS_STAGE_SUFFIX
        def config = values.collect()
        cbtsStageConfigs[stageName] = config
        return [(stageName): config]
    }
}

// Groovy's native sort must not call a CPS-transformed key closure.
@NonCPS
def sortCbtsStageNames(List names, Map configs) {
    return names.sort { configs[it][2] as int }
}

// CBTS narrows the command-selected scope except for stages added by --extra-stage.
def filterCbtsStageJobs(parallelJobsFiltered, testFilter) {
    def cbts = testFilter[(CBTS_RESULT)]
    if (cbts == null) {
        return parallelJobsFiltered
    }

    def stageSuffix = cbts.cbts_test_db_artifact_path ? CBTS_STAGE_SUFFIX : ""
    def narrowed = (cbts.affected_stage_split_counts ?: [:]).keySet()
    def affectedSet = (cbts.affected_stages ?: []).collect {
        (stageSuffix && narrowed.contains(it)) ? (it + stageSuffix) : it
    } as Set
    def autoTriggerTags = cbts.scope == "coverage" ? (testFilter[(AUTO_TRIGGER_TAG_LIST)] ?: []) : []
    def filtered = parallelJobsFiltered.findAll { key, _ ->
        return isExtraStage(key, testFilter) || autoTriggerTags.any { key.contains(it) } || affectedSet.contains(key) ||
               (cbts.sanity_required && key =~ /PackageSanityCheck|CPU-WheelRelease/) ||
               (cbts.enable_multi_gpu && key =~ /\d+_GPUs/)
    }

    // Full-scope runs can rebalance. Explicit stage selections keep their
    // original group IDs and split counts, then intersect after pytest-split.
    def narrowedJobs = filtered.findAll { key, _ ->
        !preserveCbtsShardScope() && cbtsStageConfigs.containsKey(key)
    }
    narrowedJobs.keySet().groupBy { it.replaceFirst(/-\d+-cbts$/, "") }.each { _, names ->
        def ordered = sortCbtsStageNames(names, cbtsStageConfigs)
        def original = ordered.first() - CBTS_STAGE_SUFFIX
        int splits = Math.min(ordered.size(), Math.max(1, cbts.affected_stage_split_counts[original] as int))
        ordered.eachWithIndex { name, index ->
            if (index >= splits) {
                filtered.remove(name)
            } else {
                cbtsStageConfigs[name][2] = index + 1
                cbtsStageConfigs[name][3] = splits
            }
        }
    }
    echo "CBTS [${cbts.scope}]: limiting command-selected scope to ${filtered.size()} stages"
    return filtered
}

// True when an exception indicates the K8s dispatcher pod this SLURM stage runs
// inside died mid-run -- kubelet eviction, container termination, or the JNLP
// agent otherwise going offline. Retrying inside such a pod is futile (every
// step runs on the dead agent and fails immediately) and its in-pod cleanup can
// no longer reach the SLURM controller, so callers stop retrying in place and
// reconcile the orphaned SLURM job / Jenkins node off-pod. Delegates to the shared
// ContextDeath.isContextDeath, which matches the same pattern set the inlined
// version used (see the contract block above) across the flattened cause chain --
// so the signal is still recognized when wrapped by the cleanup's AbortException
// (e.g. "Error during clean up SLURM resources: ... marked offline: Pod failed
// (Reason: Evicted ...)") -- and additionally traverses suppressed causes.
boolean isDispatcherPodFailure(Throwable e) {
    return ContextDeath.isContextDeath(e)
}

def runLLMTestlistOnSlurm(pipeline, platform, testList, config=VANILLA_CONFIG, stageName="Undefined", splitId=1, splits=1, gpuCount=1, nodeCount=1, runWithSbatch=false, skipInstallWheel=false, String outerAttemptTag="", boolean useClusterDurations=false, Integer infraRetryMax=null, Map sbatchOverrides=[:])
{
  echo "Run Slurm job with native sbatch: $runWithSbatch"
  if (isModelExpressStage(stageName) && !runWithSbatch) {
    // Only the sbatch runner starts the ModelExpress services; without them every row would skip.
    error "ModelExpress Slurm stages must run with sbatch (runWithSbatch=true): ${stageName}"
  }

  // Capture the outer node before entering a nested SLURM compute agent.
  String dispatcherNodeName = env.NODE_NAME

  // Per-stage override of the SLURM infra-retry budget (from opts.infraRetryMax,
  // threaded via the dispatcher's retryContext). Lets resource-scarce pools cap
  // or disable stage-level retries (0 = no retry). Null falls back to the global.
  int slurmInfraRetryMax = resolveInfraRetryMax(InfraFailure.SLURM, infraRetryMax)

  def attempt = 0
  // Avoided SLURM nodes keyed by cluster. The platform can resolve to a
  // different cluster on each attempt (auto: platforms pick one at random), and
  // a node name from one cluster is unknown to another's controller -- passing
  // it to --exclude makes sbatch hard-fail with "Invalid node name specified".
  // Keying by cluster lets each attempt exclude only nodes that belong to the
  // cluster it actually submits to.
  def avoidedSlurmNodeListsByCluster = [:]

  while (true) {
    attempt++
    Map attemptPlacementContext = [
      excludedSlurmNodeListsByCluster: avoidedSlurmNodeListsByCluster.collectEntries { c, ns -> [(c): ns.collect()] }
    ]
    // Describes this attempt so the stage body can suppress its junit when a
    // retryable infra failure means another attempt will follow (mirrors the K8s
    // path's retryContext). scope=SLURM so classification/budget match this loop.
    // Shared by result suppression and the retry decision for this attempt only.
    Map slurmRetryContext = [
      scope: InfraFailure.SLURM,
      dispatcherNodeName: dispatcherNodeName,
      stageName: stageName,
      attempt: attempt,
      backoffMs: 60L * 1000L,
      infraRetryMax: slurmInfraRetryMax,
    ]
    try {
      if (attempt > 1) {
        echo "[INFRA-RETRY] ${stageName}: Starting attempt ${attempt} of ${slurmInfraRetryMax + 1}"
        if (!avoidedSlurmNodeListsByCluster.isEmpty()) {
          echo "[INFRA-RETRY] ${stageName}: avoiding prior SLURM node list(s): " +
               avoidedSlurmNodeListsByCluster.collect { c, ns -> "${c}: ${ns.join(' ')}" }.join('; ')
        }
      }

      // Each attempt uploads its own test-result artifact under a unique name so
      // the attempt-1 tar (already in Artifactory from its finally block) is not
      // clobbered and the ensureStageResultNotUploaded guard does not trip on
      // the retry. First attempt keeps the canonical unsuffixed name so existing
      // downstream consumers (dashboards, the JIRA bot, etc.) are unaffected.
      //
      // outerAttemptTag is the K8s outer dispatcher pod's tag ("" for outer
      // attempt 1, "-pod-${N}" for outer attempt N>=2). Prefixing the inner
      // postTag with it ensures the new dispatcher pod's inner attempt 1
      // upload doesn't collide with the dead pod's already-recorded upload
      // in GlobalState.uploadResultStageNames.
      def innerSuffix = (attempt == 1) ? "" : "-attempt-${attempt}"
      def postTag = "${outerAttemptTag}${innerSuffix}"

      if (nodeCount > 1 || runWithSbatch) {
        runLLMTestlistWithSbatch(pipeline, platform, testList, config, stageName, splitId, splits, gpuCount, nodeCount, skipInstallWheel, postTag, useClusterDurations, attemptPlacementContext, slurmRetryContext, sbatchOverrides)
      } else {
        runLLMTestlistWithAgent(pipeline, platform, testList, config, stageName, splitId, splits, gpuCount, skipInstallWheel, postTag, useClusterDurations, attemptPlacementContext, slurmRetryContext)
      }

      // Job succeeded
      if (attempt > 1) {
        echo "[INFRA-RETRY] ${stageName}: Succeeded on attempt ${attempt}"
      }
      return

    } catch (InterruptedException e) {
      // User abort / pipeline timeout -- never retry
      throw e
    } catch (Exception e) {
      // classifyFailure() handles FlowInterruptedException + exit-code-143 +
      // typed throws + originating-step evidence and cause-chain fallback, returning one of
      // PipelineInterruption / InfraFailure / UserFailure. Scope=SLURM
      // ensures we only match catalog rows tagged SLURM or BOTH.
      def c = classifyFailure(pipeline, e, InfraFailure.SLURM, slurmRetryContext)
      if (c instanceof PipelineInterruption) throw e
      if (!(c instanceof InfraFailure)) {
        // UserFailure -> don't retry, but leave a trace: a failure whose
        // exception matches no catalog pattern lands here and would
        // otherwise decline the retry with no log output at all.
        echo "[INFRA-RETRY] ${stageName}: SLURM attempt failed with no infra pattern matched (classified as user failure); not retrying. Exception: ${e.toString()}"
        throw e
      }

      // A compute-agent failure does not imply the outer dispatcher died.
      // Only retry in place when that dispatcher is still online.
      if (!dispatcherNodeName || !CloudManager.isNodeOnline(dispatcherNodeName)) {
        echo "[INFRA-RETRY] ${stageName}: dispatcher is offline or unknown; not retrying in place. Failing closed for off-pod reconciliation."
        throw e
      }

      rememberAvoidedSlurmNodeLists(avoidedSlurmNodeListsByCluster, attemptPlacementContext.lastSlurmClusterName, attemptPlacementContext.lastSlurmNodeList, stageName)

      def effectiveMax = (c.severity == InfraFailure.PERSISTENT) ? Math.min(1, slurmInfraRetryMax) : slurmInfraRetryMax

      if (attempt > effectiveMax) {
        echo "[INFRA-RETRY] ${stageName}: Infrastructure failure (${c.detectedPattern}) " +
             "but max retries (${effectiveMax}) exhausted after ${attempt} attempts. Failing."
        throw c
      }
      if (!hasBudgetForInfraRetry(pipeline, stageName, InfraFailure.SLURM, c, attempt, effectiveMax, 60L * 1000L, true)) {
        echo "[INFRA-RETRY] ${stageName}: Infrastructure failure (${c.detectedPattern}) is retryable, " +
             "but remaining CI timeout budget is too small for another SLURM attempt. Failing without retry."
        throw c
      }

      echo "[INFRA-RETRY] ${stageName}: Infrastructure failure detected on attempt ${attempt}: " +
           "${c.detectedPattern}"
      echo "[INFRA-RETRY] ${stageName}: Exception: ${e.toString()}"
      echo "[INFRA-RETRY] ${stageName}: Will retry (attempt ${attempt + 1} of ${effectiveMax + 1}) after 60s cooldown."

      sleep(60)
      // The dispatcher may have gone offline during cooldown.
      if (!dispatcherNodeName || !CloudManager.isNodeOnline(dispatcherNodeName)) {
        echo "[INFRA-RETRY] ${stageName}: dispatcher is offline or unknown after cooldown; " +
             "not starting another SLURM attempt."
        throw e
      }
    }
  }
}

def trimForStageList(stageNameList)
{
    if (stageNameList == null) {
        return null
    }
    def trimedList = []
    stageNameList.each { stageName ->
        trimedList.add(stageName.trim().replaceAll('\\\\', ''))
    }
    return trimedList
}

// Check if a stage key matches a pattern.
// Supports exact match and wildcard '*' for glob-style matching.
// Uses Pattern.quote() to safely handle special characters in stage names.
// Examples: "A10-PyTorch-1" (exact), "*PerfSanity*" (contains), "A10-*" (prefix).
def stageMatchesPattern(String key, String pattern) {
    if (!pattern.contains('*')) {
        return key == pattern
    }
    def regex = '^' + pattern.split('\\*', -1).collect { java.util.regex.Pattern.quote(it) }.join('.*') + '$'
    return key ==~ regex
}

// Check if a stage key matches any pattern in the list.
def stageMatchesAnyPattern(String key, List patterns) {
    def originalKey = key.endsWith(CBTS_STAGE_SUFFIX) ? key - CBTS_STAGE_SUFFIX : key
    return patterns.any { pattern ->
        stageMatchesPattern(key, pattern) || stageMatchesPattern(originalKey, pattern)
    }
}

def isExtraStage(String stageName, Map filters) {
    def originalName = stageName.endsWith(CBTS_STAGE_SUFFIX)
        ? stageName.substring(0, stageName.length() - CBTS_STAGE_SUFFIX.length())
        : stageName
    return (filters[(EXTRA_STAGE_LIST)] ?: []).any { pattern ->
        stageMatchesPattern(originalName, pattern)
    }
}

// Return the OpenSearch regexp for sibling shards and their CBTS variants.
String getTestReuseStagePattern(String stageName) {
    def stageNamePrefix = stageName.replaceFirst(/-\d+(_of_\d+)?(-cbts)?$/, "")
    return "${stageNamePrefix}-[0-9]+(_of_[0-9]+)?(-cbts)?"
}

def failMaintenanceStage(String stageName, String reason) {
    GlobalState.maintenanceSkips.add(stageName)
    echo "Skip - Resource maintenance is in progress. No test agent was launched."
    echo "Skip reason: ${reason}"
    catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE') {
        error "Stage '${stageName}' was not executed because of resource maintenance."
    }
}

def warnUnmatchedMaintenancePatterns(Collection stageNames, List patterns) {
    (patterns ?: []).findAll { pattern ->
        !stageNames.any { stageName ->
            stageMatchesPattern(stageName.toString(), pattern.toString())
        }
    }.each { pattern ->
        echo "WARNING: Maintenance pattern '${pattern}' matched no selected stage in this job."
    }
}

def escapeMaintenanceHtml(def value) {
    return value.toString()
        .replace('&', '&amp;')
        .replace('<', '&lt;')
        .replace('>', '&gt;')
        .replace("'", '&#39;')
        .replace('"', '&quot;')
}

def appendMaintenanceSummary(Map globalVars) {
    try {
        if (!GlobalState.maintenanceSkips) {
            return
        }

        def parents = globalVars[ACTION_INFO]?.get('parents') ?: []
        if (parents.size() < 2) {
            echo "WARNING: No parent job found to append the maintenance summary."
            return
        }

        def parentJob = parents[-2]
        def buildLabel = "${escapeMaintenanceHtml(env.JOB_NAME)} #${escapeMaintenanceHtml(env.BUILD_NUMBER)}"
        def buildUrl = escapeMaintenanceHtml(env.BUILD_URL)
        def stages = GlobalState.maintenanceSkips.collect { stageName ->
            "<b>${escapeMaintenanceHtml(stageName)}</b>"
        }.unique().join('<br/>')
        def reason = escapeMaintenanceHtml(globalVars[MAINTENANCE_ENTRIES].reason)
        def summary = "<span data-maintenance-warning='true'>" +
            "<b>Resource maintenance in <a href='${buildUrl}'>${buildLabel}</a>:</b> ${reason}<br/>" +
            "<b>Affected stages:</b><br/>${stages}</span><br/>"
        trtllm_utils.appendBuildDescription(
            this, parentJob['name'], parentJob['build_number'], summary)
        echo "Appended maintenance summary to parent build ${parentJob['name']} #${parentJob['build_number']}."
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "WARNING: Failed to append maintenance summary: ${e.toString()}"
    }
}

// Test filter flags
// Multi-GPU stages matching any entry here run inside the single-GPU job
// instead of waiting for the separate multi-GPU dispatch (which requires
// the 'ci: full pre-merge approved' label). Supports exact names and
// wildcard (*) patterns.
@Field
def MULTI_GPU_RUN_WITH_SINGLE = [
    // Add stage patterns here, e.g.:
    // "DGX_H100-2_GPUs-*",
]

@Field
def REUSE_TEST = "reuse_test"
@Field
def REUSE_STAGE_LIST = "reuse_stage_list"
@Field
def ENABLE_SKIP_TEST = "skip_test"
@Field
def TEST_STAGE_LIST = "stage_list"
@Field
def GPU_TYPE_LIST = "gpu_type"
@Field
def TEST_BACKEND = "test_backend"
@Field
def IS_POST_MERGE = "post_merge"
// Set by L0_MergeRequest.groovy outside the official post-merge pipeline, where post-merge perf-sanity
// stages run only when --stage-list or --extra-stage names them.
@Field
def SKIP_POST_MERGE_PERF_SANITY = "skip_post_merge_perf_sanity"
@Field
def ADD_MULTI_GPU_TEST = "add_multi_gpu_test"
@Field
def ONLY_MULTI_GPU_TEST = "only_multi_gpu_test"
@Field
def DISABLE_MULTI_GPU_TEST = "disable_multi_gpu_test"
@Field
def EXTRA_STAGE_LIST = "extra_stage"
@Field
def MULTI_GPU_FILE_CHANGED = "multi_gpu_file_changed"
@Field
def ONLY_ONE_GROUP_CHANGED = "only_one_group_changed"
@Field
def AUTO_TRIGGER_TAG_LIST = "auto_trigger_tag_list"
@Field
def DEBUG_MODE = "debug"
@Field
def DETAILED_LOG = "detailed_log"
@Field
def CBTS_RESULT = "cbts_result"
// Pipeline-level CBTS coverage eligibility, decided in L0_MergeRequest.groovy.
@Field
def CBTS_COVERAGE = "cbts_coverage"
@Field
def INFRA_DRY_RUN = "infra_dry_run"
// Suffix for CBTS-narrowed stages so they cannot be reused as whole non-CBTS stages.
// Their individual passed testcases may still be reused through an OpenSearch query.
// A suffix (not prefix) keeps the GPU type as the first '-' token for positional parsers.
@Field
def CBTS_STAGE_SUFFIX = "-cbts"
@Field
def testFilter = [
    (REUSE_TEST): null,
    (REUSE_STAGE_LIST): null,
    (ENABLE_SKIP_TEST): false,
    (TEST_STAGE_LIST): null,
    (GPU_TYPE_LIST): null,
    (TEST_BACKEND): null,
    (IS_POST_MERGE): false,
    (SKIP_POST_MERGE_PERF_SANITY): false,
    (ADD_MULTI_GPU_TEST): false,
    (ONLY_MULTI_GPU_TEST): false,
    (DISABLE_MULTI_GPU_TEST): false,
    (EXTRA_STAGE_LIST): null,
    (MULTI_GPU_FILE_CHANGED): false,
    (ONLY_ONE_GROUP_CHANGED): "",
    (DEBUG_MODE): false,
    (AUTO_TRIGGER_TAG_LIST): [],
    (DETAILED_LOG): false,
    (CBTS_RESULT): null,
    (CBTS_COVERAGE): false,
    (INFRA_DRY_RUN): false,
]

@Field
def GITHUB_PR_API_URL = "github_pr_api_url"
@Field
def CACHED_CHANGED_FILE_LIST = "cached_changed_file_list"
@Field
def ACTION_INFO = "action_info"
@Field
def IMAGE_KEY_TO_TAG = "image_key_to_tag"
@Field
def TRTLLM_VERSION_OVERRIDE = "trtllm_version_override"
@Field
def RUN_MODE = "run_mode"
@Field
def JOB_TYPE = "job_type"
// BUILD_NUMBER of the official post-merge pipeline, set by L0_MergeRequest.groovy; null for
// every other pipeline. Selects stages using their -k_of_N suffix.
@Field
def POST_MERGE_BUILD_NUMBER = "post_merge_build_number"
@Field
def MAINTENANCE_ENTRIES = "maintenance_entries"
// Whether this pipeline asked for BOLT-optimized binaries. Resolved once by
// L0_MergeRequest.groovy::resolveBoltConsume and propagated here in globalVars,
// so the release wheel below follows the same switch as the build tarball
// instead of inventing a second answer to "is BOLT on".
@Field
def BOLT_CONSUME_BUILD = "bolt_consume_build"
@Field
def BOLT_CONSUME_TRIPLES = "bolt_consume_triples"
@Field
def BOLT_PROFILE_REF = "bolt_profile_ref"
@Field
def BOLT_PUBLISH_VARIANT = "bolt_publish_variant"
@Field
def BOLT_PROFILE_BRANCH = "bolt_profile_branch"
// BOLT settings resolved from globalVars before dispatching test branches.
BOLT_PINNED_REF = ""
BOLT_TEST_BOLTED_TARBALL = false
// Release scripts repository as [url: ..., commit: ...], resolved by L0_MergeRequest.
TRTLLM_RELEASE_REPO = null
@Field
def globalVars = [
    (GITHUB_PR_API_URL): null,
    (CACHED_CHANGED_FILE_LIST): null,
    (ACTION_INFO): null,
    (IMAGE_KEY_TO_TAG): [:],
    (TRTLLM_VERSION_OVERRIDE): null,
    (RUN_MODE): null,
    (MAINTENANCE_ENTRIES): [reason: "", patterns: []],
    (BOLT_CONSUME_BUILD): false,
    (BOLT_CONSUME_TRIPLES): "",
    // Pre-declared so updateMapWithJson() populates it from the parent: that
    // helper only updates keys already present here, so an absent key is
    // silently dropped -- which for this one would mean running unpinned
    // without saying so.
    (BOLT_PROFILE_REF): "",
    (BOLT_PUBLISH_VARIANT): false,
    (BOLT_PROFILE_BRANCH): "",
    (JOB_TYPE): null,
    // Pre-declared so updateMapWithJson() populates it from the parent.
    (POST_MERGE_BUILD_NUMBER): null,
    "TRTLLM_RELEASE_REPO": null,
    "LLM_DOCKER_IMAGE": null,
]

class GlobalState {
    static def uploadResultStageNames = []
    static def stageAttemptEstimateMs = [:]
    static def stageAttemptEstimateDetails = [:]
    static def maintenanceSkips = []

    // HOST_NODE_NAME to starting port section map
    // This map maintains the next available starting port for each host node
    // to avoid port conflicts when running parallel tests on the same node.
    // Key: HOST_NODE_NAME (e.g., "node-01.cluster.local")
    // Value: Next available starting port number for that node
    static def hostNodePortMap = [:]

    // Port allocation configuration
    static final int BASE_PORT = 10000           // Base starting port
    static final int PORT_SECTION_SIZE = 1000    // Number of ports per section/stage
    static final int MAX_PORT = 32000            // Maximum port number to avoid system ports
}

def recordRenderedStageAttemptEstimate(pipeline, String llmSrc, String testListPath, String stageName, def renderedTestCount, String clusterName=null)
{
    def estimate = trtllm_utils.estimateRenderedStageAttemptMillis(pipeline, llmSrc, testListPath, stageName, renderedTestCount, clusterName)
    if (estimate.error) {
        echo "[CI-BUDGET] ${stageName}: failed to read .test_durations; using count-based estimate. Error: ${estimate.error}"
    }

    GlobalState.stageAttemptEstimateMs[stageName] = estimate.estimatedMs
    GlobalState.stageAttemptEstimateDetails[stageName] = [
        renderedCount: estimate.renderedCount,
        knownCount: estimate.knownCount,
        unknownCount: estimate.unknownCount,
    ]
    echo "[CI-BUDGET] ${stageName}: recorded test runtime estimate " +
         "${trtllm_utils.formatCiBudgetMillis(estimate.estimatedMs)} " +
         "(rendered=${estimate.renderedCount}, known=${estimate.knownCount}, unknown=${estimate.unknownCount})"
}

long estimateStageRetryRuntimeMs(String stageName, String scope)
{
    Long testEstimateValue = trtllm_utils.parseCiBudgetLong(GlobalState.stageAttemptEstimateMs[stageName])
    long testEstimateMs = testEstimateValue != null ? testEstimateValue : 0L
    if (testEstimateMs > 0L) {
        long overheadMs = scope == InfraFailure.SLURM ? 45L * 60L * 1000L : 30L * 60L * 1000L
        return testEstimateMs + overheadMs
    }
    return scope == InfraFailure.SLURM ? 4L * 60L * 60L * 1000L : 2L * 60L * 60L * 1000L
}

long retrySafetyMarginMs(String scope)
{
    return scope == InfraFailure.SLURM ? 20L * 60L * 1000L : 15L * 60L * 1000L
}

// Resolve a per-stage infra-retry override (opts.infraRetryMax) against its
// scope's global budget. The override may only CAP or DISABLE retries, never
// exceed the global (which bounds CI time / worst-case attempts), so it is
// clamped to [0, scopeDefault]; e.g. with the default of 1, infraRetryMax=2
// still yields 1, and infraRetryMax=0 disables. Null falls back to the default.
int resolveInfraRetryMax(String scope, Integer override)
{
    int scopeDefault = (scope == InfraFailure.SLURM) ? SLURM_INFRA_RETRY_MAX : K8S_INFRA_RETRY_MAX
    if (override == null) {
        return scopeDefault
    }
    return Math.max(0, Math.min(override, scopeDefault))
}

int retryMaxForFailure(String scope, InfraFailure failure, Integer infraRetryMax=null)
{
    // Per-stage override caps the scope default (see resolveInfraRetryMax); a
    // PERSISTENT failure is still capped to at most one retry, so infraRetryMax=0
    // disables retries for every severity.
    int base = resolveInfraRetryMax(scope, infraRetryMax)
    return (failure.severity == InfraFailure.PERSISTENT) ? Math.min(1, base) : base
}

boolean hasBudgetForInfraRetry(def pipeline, String stageName, String scope, InfraFailure failure, int attempt, int effectiveMax, long backoffMs, boolean logDecision)
{
    if (attempt > effectiveMax) {
        return false
    }
    long estimateMs = estimateStageRetryRuntimeMs(stageName, scope)
    long safetyMs = retrySafetyMarginMs(scope)
    return trtllm_utils.canSpendCiBudget(pipeline, [
        globalVars: globalVars,
        label: "infra-retry:${scope}:${stageName}:attempt-${attempt + 1}",
        estimateMs: estimateMs,
        backoffMs: backoffMs,
        safetyMs: safetyMs,
        logDecision: logDecision,
    ])
}

def classifyFailure(def pipeline, Throwable error, String scope, Map retryContext=null)
{
    // Interruptions carry their own reasons; do not collect step logs while cancelling.
    if (error instanceof TrtllmCiException || FailureClassifier.hasInterruption(error)) {
        return FailureClassifier.classify(error, scope)
    }

    // Reuse evidence only when it was collected for this exact error and classification scope.
    boolean cachedForFailure = retryContext?.failureEvidence != null &&
        retryContext.failureEvidenceError == error && retryContext.failureEvidenceScope == scope
    Map evidence = cachedForFailure ? retryContext.failureEvidence : null
    if (evidence == null) {
        evidence = FailureEvidenceCollector.collectOriginatingStepEvidence(pipeline, error, FailureClassifier.failureEvidenceQueries(scope))
        if (evidence.collectionStatus == "MATCHED") {
            echo "[FAILURE-EVIDENCE] ${scope}: originating step matched ${evidence.matchedQueryId} [${evidence.matchedTerms.join(', ')}]"
        }
        if (retryContext != null) {
            retryContext.failureEvidence = evidence
            retryContext.failureEvidenceError = error
            retryContext.failureEvidenceScope = scope
        }
    }
    return FailureClassifier.classify(error, scope, evidence)
}

// Classify a run_tests.py test failure from failure_evidence.log, which holds the output
// of the pytest sessions behind the verdict: the reruns that still failed, or the runs
// not eligible for rerun. The run_tests.py step log cannot be used: it also carries the
// sessions that passed and the failure-signature list itself, which names infra errors.
def classifyRunTestsFailure(def pipeline, Throwable error, String stageName, String scope)
{
    String evidenceLog = "${WORKSPACE}/${stageName}/failure_evidence.log"
    Map evidence = [source: "RUN_TESTS_FAILURE_LOG", collectionStatus: "NO_MATCH"]
    if (fileExists(evidenceLog)) {
        def match = FailureEvidenceCollector.matchQueries(
            readFile(evidenceLog), FailureClassifier.failureEvidenceQueries(scope))
        if (match.matchedQueryId != null) {
            evidence = [
                source: "RUN_TESTS_FAILURE_LOG",
                collectionStatus: "MATCHED",
                matchedQueryId: match.matchedQueryId,
                matchedTerms: match.matchedTerms,
                matchedMessage: match.matchedMessage,
            ]
            echo "[FAILURE-EVIDENCE] ${scope}: failure_evidence.log matched ${match.matchedQueryId} [${match.matchedTerms.join(', ')}]"
        }
    }
    return FailureClassifier.classify(error, scope, evidence)
}

// agentLossWins: terminal verdicts may replace primaryError, so propagate a secondary
// agent loss unless primaryError is itself an interruption.
def preservePrimaryFailure(Throwable primaryError, boolean agentLossWins=false, Closure actions)
{
    try {
        actions()
    } catch (Exception e) {
        // Post-processing failures must not replace the failure that triggered them.
        // K8s node removal is secondary; control and unknown interruptions still win.
        if (primaryError == null || FailureClassifier.classify(e, InfraFailure.K8S) instanceof PipelineInterruption) throw e
        if (agentLossWins && !FailureClassifier.hasInterruption(primaryError) && FailureClassifier.hasInterruption(e)) throw e
        // Keep agent loss on the primary so outer handlers do not retry on a dead dispatcher.
        FailureClassifier.attachAgentLoss(primaryError, e)
        echo "[INFRA-RETRY] Secondary failure while handling ${primaryError}:\n${Utils.getStackTrace(e)}"
    }
}

boolean retryContextAllowsRetry(def pipeline, Map retryContext, Throwable error, boolean logDecision=false)
{
    if (retryContext == null || error == null) {
        return false
    }
    String scope = retryContext.scope ?: InfraFailure.K8S
    def classified = classifyFailure(pipeline, error, scope, retryContext)
    if (!(classified instanceof InfraFailure)) {
        return false
    }
    if (scope == InfraFailure.SLURM) {
        String dispatcherNodeName = retryContext.dispatcherNodeName
        if (!dispatcherNodeName || !CloudManager.isNodeOnline(dispatcherNodeName)) {
            return false
        }
    }
    Long parsedAttempt = trtllm_utils.parseCiBudgetLong(retryContext.attempt)
    int attempt = parsedAttempt != null ? parsedAttempt as int : 1
    int effectiveMax = retryContext.launchOnly ?
        resolveInfraRetryMax(scope, retryContext.infraRetryMax as Integer) :
        retryMaxForFailure(scope, classified, retryContext.infraRetryMax as Integer)
    Long parsedBackoffMs = trtllm_utils.parseCiBudgetLong(retryContext.backoffMs)
    long backoffMs = parsedBackoffMs != null ? parsedBackoffMs : 60L * 1000L
    return hasBudgetForInfraRetry(pipeline, retryContext.stageName ?: "Unknown", scope, classified, attempt, effectiveMax, backoffMs, logDecision)
}

def rememberAvoidedKubernetesHostNodes(List avoidedNodes, def nodes, String stageName)
{
    def hostNodes = trtllm_utils.normalizeKubernetesHostNames(nodes)
    hostNodes.each { nodeName ->
        if (!avoidedNodes.contains(nodeName)) {
            avoidedNodes << nodeName
        }
    }
    if (!hostNodes.isEmpty()) {
        echo "[INFRA-RETRY] ${stageName}: recorded Kubernetes host node(s) for retry avoidance: ${hostNodes.join(', ')}"
    }
}

def rememberAvoidedSlurmNodeLists(Map avoidedNodeListsByCluster, String clusterName, def nodes, String stageName)
{
    // Without the cluster the node ran on we can't safely exclude it (a node name
    // is only valid on its own cluster's controller), so skip -- degrading to no
    // avoidance rather than risking a cross-cluster "Invalid node name" submit.
    if (!clusterName) {
        return
    }
    def nodeLists = trtllm_utils.normalizeSlurmNodeLists(nodes)
    if (nodeLists.isEmpty()) {
        return
    }
    def clusterNodeLists = avoidedNodeListsByCluster.get(clusterName)
    if (clusterNodeLists == null) {
        clusterNodeLists = []
        avoidedNodeListsByCluster.put(clusterName, clusterNodeLists)
    }
    nodeLists.each { nodeList ->
        if (!clusterNodeLists.contains(nodeList)) {
            clusterNodeLists << nodeList
        }
    }
    echo "[INFRA-RETRY] ${stageName}: recorded SLURM node list(s) for retry avoidance on ${clusterName}: ${nodeLists.join(', ')}"
}

def readSlurmWorkspaceFile(def pipeline, Map remote, String path, String stageName, int numRetries=1)
{
    try {
        def value = LocalTimeout.convert("read a SLURM workspace file") { Utils.exec(
            pipeline,
            script: Utils.sshUserCmd(
                remote,
                Utils.bashWrappedRemoteCmd("cat ${path} 2>/dev/null || true")
            ),
            returnStdout: true,
            numRetries: numRetries
        ) }.trim()
        return value.readLines().collect { it.trim() }.find { it } ?: ""
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        // Propagate agent loss and let the caller switch frontends on a connection failure.
        // Other read errors leave the metadata unavailable.
        if (trtllm_utils.hasAgentOfflineFailure(e) || CloudManager.isSlurmFrontendConnectionFailure(pipeline, e)) {
            throw e
        }
        echo "[INFRA-RETRY] ${stageName}: unable to read SLURM metadata file ${path}: ${e.toString()}"
        return ""
    }
}

// State flows through the mutated placementContext map (read by the retry
// loop); this records into it and returns nothing.
def recordSlurmPlacementContext(Map placementContext, String slurmJobID, def nodeList, String stageName)
{
    if (placementContext == null) {
        return
    }

    if (isValidSlurmJobId(slurmJobID)) {
        placementContext.slurmJobId = slurmJobID
    }

    def normalized = trtllm_utils.normalizeSlurmNodeLists(nodeList)
    if (!normalized.isEmpty()) {
        placementContext.lastSlurmNodeList = normalized.join(' ')
        def jobLabel = slurmJobID ? "job ${slurmJobID}" : "job"
        echo "[INFRA-RETRY] ${stageName}: SLURM ${jobLabel} ran on node list(s): ${placementContext.lastSlurmNodeList}"
    }
}

def captureSlurmWorkspaceMetadata(def pipeline, Map remote, String jobWorkspace, Map placementContext, String stageName)
{
    def metadata = [slurmJobId: null, nodeList: null]
    if (!jobWorkspace) {
        return metadata
    }

    metadata.slurmJobId = readSlurmWorkspaceFile(pipeline, remote, "${jobWorkspace}/slurm_job_id.txt", stageName)
    if (metadata.slurmJobId && !isValidSlurmJobId(metadata.slurmJobId)) {
        // A garbage value (e.g. an error message that landed in the file) must
        // not be recorded or later fed into sacct/scontrol diagnostics.
        echo "[INFRA-RETRY] ${stageName}: ignoring non-numeric SLURM job ID '${metadata.slurmJobId}' from ${jobWorkspace}/slurm_job_id.txt"
        metadata.slurmJobId = null
    }
    metadata.nodeList = readSlurmWorkspaceFile(pipeline, remote, "${jobWorkspace}/slurm_node_list.txt", stageName)
    if (placementContext != null && metadata.slurmJobId) {
        placementContext.slurmJobId = metadata.slurmJobId
    }
    def normalized = trtllm_utils.normalizeSlurmNodeLists(metadata.nodeList)
    if (placementContext != null && !normalized.isEmpty()) {
        placementContext.lastSlurmNodeList = normalized.join(' ')
        metadata.nodeList = placementContext.lastSlurmNodeList
    }
    return metadata
}

def captureSlurmJobNodeList(def pipeline, SlurmCluster cluster, String clusterName, String slurmJobID, Map placementContext, String stageName, String jobWorkspace=null)
{
    if (placementContext == null) {
        return
    }

    def capturedJobID = slurmJobID
    def nodeList = null
    try {
        CloudManager.withSlurmFrontendFailover(pipeline, clusterName, cluster) { remote ->
            def metadata = captureSlurmWorkspaceMetadata(pipeline, remote, jobWorkspace, placementContext, stageName)
            capturedJobID = capturedJobID ?: metadata.slurmJobId
            nodeList = metadata.nodeList
            if (!capturedJobID && jobWorkspace) {
                capturedJobID = readSlurmWorkspaceFile(pipeline, remote, "${jobWorkspace}/slurm_job_id.txt", stageName, 3)
                recordSlurmPlacementContext(placementContext, capturedJobID, null, stageName)
            }
            if (!nodeList && jobWorkspace) {
                nodeList = readSlurmWorkspaceFile(pipeline, remote, "${jobWorkspace}/slurm_node_list.txt", stageName, 3)
            }
            // Digit-only revalidation: capturedJobID may come from the caller or
            // a raw workspace-file read, and an invalid value here would produce
            // the same "Invalid job id specified" noise in sacct/scontrol.
            if (!isValidSlurmJobId(capturedJobID)) {
                return
            }

            if (nodeList) {
                return
            }

            nodeList = LocalTimeout.convert("query the job node list") { Utils.exec(
                pipeline,
                script: Utils.sshUserCmd(
                    remote,
                    "\"bash -c 'sacct -j ${capturedJobID} --format=NodeList -Pn --allocations 2>/dev/null | head -1 || true'\""
                ),
                returnStdout: true,
                numRetries: 1
            ) }.trim()
            if (!nodeList) {
                nodeList = LocalTimeout.convert("query the job node list") { Utils.exec(
                    pipeline,
                    script: Utils.sshUserCmd(
                        remote,
                        "\"bash -c 'scontrol show job ${capturedJobID} 2>/dev/null | tr \" \" \"\\n\" | sed -n \"s/^NodeList=//p\" | head -1 || true'\""
                    ),
                    returnStdout: true,
                    numRetries: 1
                ) }.trim()
            }
        }
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        if (trtllm_utils.hasAgentOfflineFailure(e)) throw e
        echo "[INFRA-RETRY] ${stageName}: unable to capture SLURM node list for job ${capturedJobID}: ${e.toString()}"
    }

    recordSlurmPlacementContext(placementContext, capturedJobID, nodeList, stageName)
}

/**
 * Allocates and returns a starting port section for the given host node.
 * This function is thread-safe and ensures each stage running on the same
 * host node gets a unique port range to avoid conflicts.
 *
 * @param hostNodeName The HOST_NODE_NAME of the node running the stage
 * @param stageName Optional stage name for logging purposes
 * @return The starting port number for this stage's port section
 */
def getStartingPortForHost(String hostNodeName, String stageName = "") {
    lock(resource: 'globalstate-hostNodePortMap') {
        def startingPort = GlobalState.hostNodePortMap.get(hostNodeName, GlobalState.BASE_PORT)

        // Store the next available starting port for this host
        def nextPort = startingPort + GlobalState.PORT_SECTION_SIZE

        // Wrap around if we exceed MAX_PORT
        if (nextPort > GlobalState.MAX_PORT) {
            nextPort = GlobalState.BASE_PORT
        }

        GlobalState.hostNodePortMap[hostNodeName] = nextPort

        return startingPort
    }
}

/**
 * Gets the HOST_NODE_NAME from the current environment.
 * Falls back to hostname if HOST_NODE_NAME is not set.
 *
 * The name must stay distinct per pod: getStartingPortForHost() hands out a
 * private port section per name.
 *
 * @return The host node name
 */
def getHostNodeName() {
    return sh(script: '''
        if [ -n "$HOST_NODE_NAME" ]; then
            echo "$HOST_NODE_NAME"
        else
            hostname -f || hostname
        fi
    ''', returnStdout: true).trim()
}

// deferCheckpointDelete leaves the delete of the attempt's checkpoints to the caller, which runs
// it where no test runs: a Slurm agent stage deletes them from its dispatcher pod. Otherwise the
// delete runs in the pod's jnlp container.
def cacheErrorAndUploadResult(pipeline, stageName, taskRunner, finallyRunner, noResultIfSuccess=false, postTag="", boolean isFinalAttempt=true, Map retryContext=null, boolean deferCheckpointDelete=false, boolean collectTimeoutResult=true)
{
    checkStageName([stageName])
    def Boolean stageIsInterrupted = false
    def Boolean stageIsFailed = true
    Throwable caughtError = null
    try {
        taskRunner()
        stageIsFailed = false
    } catch (InterruptedException e) {
        caughtError = e
        stageIsInterrupted = true
        throw e
    } catch (Exception e) {
        caughtError = e
        throw e
    } finally {
        preservePrimaryFailure(caughtError) {
        ensureStageResultNotUploaded(stageName + postTag)
        if (stageIsInterrupted) {
            echo "Stage is interrupted, skip to upload test result."
        } else {
            // Temporarily disable to reduce the log size
            // sh 'if [ "$(id -u)" -eq 0 ]; then dmesg || true; fi'
            boolean shouldProcessResults = !noResultIfSuccess || stageIsFailed
            if (shouldProcessResults) {
            // Suppress synthetic stage-fail XML and junit() when this attempt is
            // an intermediate retry that classified as a retryable infra failure.
            // Without this, every transient pod-level failure poisons the per-build
            // junit report with a permanent "Stage Failed" entry that the retry
            // (on a fresh pod) cannot remove. The tar artifact is still uploaded
            // for forensics; only the in-build test reporting is gated.
            boolean suppressTestReporting = false
            if (stageIsFailed && caughtError != null) {
                if (retryContext != null) {
                    suppressTestReporting = retryContextAllowsRetry(pipeline, retryContext, caughtError, false)
                } else if (!isFinalAttempt) {
                    def c = classifyFailure(pipeline, caughtError, InfraFailure.K8S)
                    suppressTestReporting = c instanceof InfraFailure
                }
                if (suppressTestReporting) {
                    suppressTestReporting = true
                    echo "[INFRA-RETRY] ${stageName}${postTag}: suppressing synthetic stage-fail XML and junit() because a retry is still planned"
                }
            }

            echo "noResultIfSuccess: ${noResultIfSuccess}, stageIsFailed: ${stageIsFailed}"
            sh "mkdir -p ${stageName}"
            finallyRunner()
            if (stageIsFailed && !suppressTestReporting) {
                if (stageIsInterrupted) {
                    echo "Stage is interrupted, skip to generate terminated unexpectedly test result."
                } else if (collectTimeoutResult && !fileExists("${stageName}/waive_refresh/report.json")) {
                    // A completed waive review already used the final timeout XML.
                    generateTimeoutTestResultXml(pipeline, stageName)
                }
                // Generate stage fail test result xml if the stage failed and there is no result*.xml
                def stageXml = generateStageFailTestResultXml(stageName, "Stage Failed", "Stage run failed without result", "results*.xml")
                if (stageXml != null) {
                    sh "echo '${stageXml}' > ${stageName}/results-stage.xml"
                }
            }
            // Redact credential-looking values (e.g. OPEN_SEARCH_DB_CREDENTIALS) before
            // writing: this file gets tar'd and uploaded to Artifactory, and Jenkins
            // credential masking only applies to console log output, not to files.
            sh "STAGE_NAME=${stageName} && env | sort | sed -E 's/^([A-Za-z0-9_]*(SECRET|TOKEN|PASSWORD|CREDENTIAL|API_KEY|_PSW)[A-Za-z0-9_]*)=.*/\\1=***REDACTED***/' > ${stageName}/debug_env.txt"
            if (isCbtsStage(stageName)) {
                freezeCbtsCoverage(stageName)
            }
            echo "Upload test results."
            if (suppressTestReporting) {
                // This attempt is superseded by a planned retry. Keep the tar for
                // forensics, but move its result XMLs aside so the top-level Collect
                // Test Result stage's junit('**/results*.xml') does not re-ingest a
                // superseded attempt's results (e.g. a results-timeout.xml left by a
                // monitor-cut still-running job) and flip the build UNSTABLE even
                // though the stage passed on retry. junit() here was already gated.
                sh """
                    cd ${stageName} && for f in results*.xml; do
                        [ -e "\$f" ] && mv "\$f" "superseded-\$f"
                    done || true
                """
            }

            // Always re-tar and re-upload the current state of ${stageName}/,
            // rather than trusting the last progress snapshot to still match it:
            // debug_env.txt, CBTS coverage freeze, a rerun merge rewriting
            // results.xml, or the superseded-file rename above can all leave the
            // last uploaded snapshot stale.
            def transformOpt = postTag ? "--transform 's|^\\(${stageName}/results[^/]*\\)\\.xml\$|\\1${postTag}.xml|'" : ""
            sh "tar -czvf results-${stageName}${postTag}.tar.gz ${transformOpt} ${stageName}/"
            uploadTestResult("results-${stageName}${postTag}.tar.gz", "test-results")
            if (deferCheckpointDelete) {
                CHECKPOINT_DELETES_ON_DISPATCHER.add("${stageName}${postTag}".toString())
            } else {
                // The jnlp container shares the pod's workspace with the tests but not its file
                // system, so the delete's netrc stays out of their reach there.
                deleteProgressArtifact(pipeline, stageName, postTag, "jnlp")
            }
            if (!suppressTestReporting) {
                if (fileExists("${stageName}/waive_refresh")) {
                    junit(testResults: "${stageName}/results*.xml", keepProperties: true)
                } else {
                    junit(testResults: "${stageName}/results*.xml")
                }
            }
            }
        }
        clearTimeoutEvidence(stageName)

        // Clean up the workspace
        sh """
            env | sort
            pwd && ls -alh
            rm -rf ./*
        """

        echo "Finished test stage execution."
        }
    }
}

def createKubernetesPodConfig(image, type, arch = "amd64", gpuCount = 1, modelExpress = false)
{
    def targetCloud = "kubernetes-cpu"
    def selectors = """
                  nvidia.com/node_type: builder
                  kubernetes.io/arch: ${arch}
                  kubernetes.io/os: linux"""
    def containerConfig = ""
    def nodeLabelPrefix = ""
    def tolerations = ""
    def extraDeviceEnv = ""
    def serviceContainerConfig = ""

    def jnlpCpuRequest = type == "slurm" ? "500m" : "1"
    def jnlpMemory = type == "slurm" ? "2Gi" : "4Gi"
    def jnlpImageName = arch == "arm64" ?
        "custom_jnlp_images_arm_linux:jdk17" :
        "custom_jnlp_images_amd_linux:jdk17-java4shell-fix"
    def jnlpImage = "artifactory.pdx.nvidia.com/sw-ipp-blossom-sre-docker-local/lambda/${jnlpImageName}"

    switch(type)
    {
    case "agent":
        containerConfig = """
                  - name: alpine
                    image: artifactory.pdx.nvidia.com/docker-remote/alpine:latest
                    command: ['cat']
                    tty: true
                    resources:
                      requests:
                        cpu: '1'
                        memory: 2Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '1'
                        memory: 2Gi
                        ephemeral-storage: 25Gi
                    imagePullPolicy: Always"""
        nodeLabelPrefix = "cpu"
        break
    case "slurm":
        containerConfig = """
                  - name: trt-llm
                    image: ${image}
                    command: ['sleep', ${POD_TIMEOUT_SECONDS_SLURM}]
                    tty: true
                    resources:
                      requests:
                        cpu: ${SLURM_CORES_REQUEST}
                        memory: ${SLURM_MEMORY_REQUEST}
                        ephemeral-storage: 100Gi
                      limits:
                        cpu: ${SLURM_CORES_LIMIT}
                        memory: ${SLURM_MEMORY_LIMIT}
                        ephemeral-storage: 100Gi
                    imagePullPolicy: Always"""
        nodeLabelPrefix = "cpu"
        break
    case "build":
    case "docs":
    case "agent-flow":
        def buildResources = BUILD_POD_RESOURCES[type]
        containerConfig = """
                  - name: trt-llm
                    image: ${image}
                    command: ['sleep', ${POD_TIMEOUT_SECONDS_BUILD}]
                    volumeMounts:
                    - name: sw-tensorrt-pvc
                      mountPath: "/mnt/sw-tensorrt-pvc"
                      readOnly: false
                    tty: true
                    resources:
                      requests:
                        cpu: ${buildResources.cpuRequest}
                        memory: ${buildResources.memoryRequest}
                        ephemeral-storage: 200Gi
                      limits:
                        cpu: ${buildResources.cpuLimit}
                        memory: ${buildResources.memoryLimit}
                        ephemeral-storage: 200Gi
                    imagePullPolicy: Always"""
        nodeLabelPrefix = "cpu"
        break
    case "package":
        containerConfig = """
                  - name: trt-llm
                    image: ${image}
                    command: ['cat']
                    tty: true
                    resources:
                      requests:
                        cpu: '1'
                        memory: 4Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '2'
                        memory: 4Gi
                        ephemeral-storage: 25Gi
                    imagePullPolicy: Always"""
        nodeLabelPrefix = "cpu"
        break
    case "cpu":
        containerConfig = """
                  - name: trt-llm
                    image: ${image}
                    command: ['sleep', ${POD_TIMEOUT_SECONDS_TEST}]
                    tty: true
                    resources:
                      requests:
                        cpu: ${TESTER_CPU_ONLY_CORES_REQUEST}
                        memory: ${TESTER_CPU_ONLY_MEMORY_REQUEST}
                        ephemeral-storage: 150Gi
                      limits:
                        cpu: ${TESTER_CPU_ONLY_CORES}
                        memory: ${TESTER_CPU_ONLY_MEMORY_LIMIT}
                        ephemeral-storage: 150Gi
                    imagePullPolicy: Always
                    volumeMounts:
                    - name: dshm
                      mountPath: /dev/shm
                    - name: scratch-trt-llm-data
                      mountPath: /scratch.trt_llm_data
                      readOnly: true
                    - name: sw-tensorrt-pvc
                      mountPath: "/mnt/sw-tensorrt-pvc"
                      readOnly: false
                    securityContext:
                      capabilities:
                        add:
                        - SYS_ADMIN"""
        nodeLabelPrefix = "cpu"
        break
    default:
        def hasMultipleGPUs = (gpuCount > 1)
        def memorySize = "${TESTER_MEMORY}"
        def storageSize = "300Gi"
        def driverVersion = REQUIRED_OPEN_DRIVER_TYPES.any { type.contains(it) } ? Constants.DEFAULT_NVIDIA_OPEN_DRIVER_VERSION : Constants.DEFAULT_NVIDIA_DRIVER_VERSION
        def cpuCount = "${TESTER_CORES}"

        if (hasMultipleGPUs)
        {
            // Not a hard requirement, but based on empirical values.
            // Keep ModelExpress services inside the existing pod resource envelope;
            // otherwise their requests can make an otherwise valid GPU pod unschedulable.
            def serviceCpuReserve = modelExpress ? 6 : 0
            def serviceMemoryReserveGi = modelExpress ? 16 : 0
            def serviceStorageReserveGi = modelExpress ? 8 : 0
            memorySize = "${gpuCount * 150 - serviceMemoryReserveGi}" + "Gi"
            storageSize = "${gpuCount * 150 - serviceStorageReserveGi}" + "Gi"
            cpuCount = "${gpuCount * 12 - serviceCpuReserve}"
        } else if (type == "b100-ts2") {
            // Four B200 PCIe pods share a node. Each pod also needs one CPU for jnlp.
            cpuCount = "6"
        }

        def gpuType = KubernetesManager.selectGPU(type)
        nodeLabelPrefix = type

        targetCloud = "kubernetes"
        // DGX Spark requires a special setting for accessing the device.
        // It has 128GB unified memory as per spec. Use half of the memory at the CPU side.
        if (type.contains("gb10x")) {
            targetCloud = "nvks-sparks-cloud"
            memorySize = "64Gi"
            tolerations = """
                tolerations:
                - key: "node_for_blossom_trt"
                  operator: "Exists"
                  effect: "NoSchedule"
            """
            extraDeviceEnv = """
                    - name: NVIDIA_VISIBLE_DEVICES
                      value: "all"
                    - name: NVIDIA_DRIVER_CAPABILITIES
                      value: "compute,utility"
            """
        }

        // The following GPU types doesn't support dynamic driver flashing.
        if (REQUIRED_NO_DRIVER_TYPES.any { type.contains(it) }) {
            if (type.contains("gb10x")) {
                selectors = """
                    kubernetes.io/arch: ${arch}
                    kubernetes.io/os: linux
                    nvidia.com/gpu.machine: NVIDIA_DGX_Spark
                    nvidia.com/tenant: blossom_trt"""
            } else {
                selectors = """
                    kubernetes.io/arch: ${arch}
                    kubernetes.io/os: linux
                    nvidia.com/gpu_type: ${gpuType}"""
            }
        } else {
            selectors = """
                    kubernetes.io/arch: ${arch}
                    kubernetes.io/os: linux
                    nvidia.com/gpu_type: ${gpuType}
                    nvidia.com/driver_version: '${driverVersion}'"""
        }

        containerConfig = """
                  - name: trt-llm
                    image: ${image}
                    command: ['sleep', ${POD_TIMEOUT_SECONDS_TEST}]
                    tty: true
                    resources:
                      requests:
                        cpu: ${cpuCount}
                        memory: ${memorySize}
                        nvidia.com/gpu: ${gpuCount}
                        ephemeral-storage: ${storageSize}
                      limits:
                        cpu: ${cpuCount}
                        memory: ${memorySize}
                        nvidia.com/gpu: ${gpuCount}
                        ephemeral-storage: ${storageSize}
                    imagePullPolicy: Always
                    volumeMounts:
                    - name: dshm
                      mountPath: /dev/shm
                    - name: scratch-trt-llm-data
                      mountPath: /scratch.trt_llm_data
                      readOnly: true
                    - name: sw-tensorrt-pvc
                      mountPath: "/mnt/sw-tensorrt-pvc"
                      readOnly: false
                    securityContext:
                      capabilities:
                        add:
                        - SYS_ADMIN
                        - SYS_PTRACE"""
        break
    }
    if (modelExpress) {
        if (arch != "amd64") {
            throw new Exception("ModelExpress CI sidecars currently support amd64 test pods only.")
        }
        extraDeviceEnv += """
                    - name: MODEL_EXPRESS_URL
                      value: "http://127.0.0.1:8001"
                    - name: TRTLLM_MX_E2E_REQUIRED
                      value: "1"
        """
        // Mirrors the ModelExpress Redis deployment and image contract.
        // The image exposes /app/modelexpress-server and accepts the port/backend settings below.
        // Use regular containers because the Jenkins Kubernetes launcher does not
        // reliably attach to pods containing restartable init-container sidecars.
        // The server waits for Redis, and the E2E preflight waits for port 8001.
        serviceContainerConfig = """
                  - name: redis
                    image: ${MODEL_EXPRESS_REDIS_IMAGE}
                    args: ["--save", "", "--appendonly", "no"]
                    ports:
                    - containerPort: 6379
                    resources:
                      requests:
                        cpu: '1'
                        memory: 4Gi
                        ephemeral-storage: 2Gi
                      limits:
                        cpu: '1'
                        memory: 4Gi
                        ephemeral-storage: 2Gi
                    imagePullPolicy: Always
                  - name: model-express-server
                    image: ${MODEL_EXPRESS_SERVER_IMAGE}
                    command: ["/bin/bash", "-c"]
                    args:
                    - |
                      until (echo > /dev/tcp/127.0.0.1/6379) >/dev/null 2>&1; do
                        sleep 1
                      done
                      exec /app/modelexpress-server --port 8001
                    env:
                    - name: MX_METADATA_BACKEND
                      value: "redis"
                    - name: REDIS_URL
                      value: "redis://127.0.0.1:6379"
                    ports:
                    - containerPort: 8001
                    resources:
                      requests:
                        cpu: '4'
                        memory: 8Gi
                        ephemeral-storage: 4Gi
                      limits:
                        cpu: '4'
                        memory: 8Gi
                        ephemeral-storage: 4Gi
                    imagePullPolicy: Always
        """
    }
    def nodeLabel = trtllm_utils.generateNodeLabel(nodeLabelPrefix)
    def pvcVolume = """
                - name: sw-tensorrt-pvc
                  persistentVolumeClaim:
                    claimName: sw-tensorrt-pvc
    """
    // Any kubernetes-cpu stage mounting this NFS must be covered by cpu-model-scratch-nfs in
    // trtllm-jenkins-shared-lib/resources/trtllm/ci/excluded_nodes.yaml.
    def llmModelVolume = """
                - name: scratch-trt-llm-data
                  nfs:
                    server: 10.117.145.14
                    path: /vol/scratch1/scratch.michaeln_blossom
    """

    // RTXPro6000D and RTX5080 use the Austin model scratch.
    if (type.contains("6000d") || type.contains("rtx-5080")) {
        llmModelVolume = """
                - name: scratch-trt-llm-data
                  nfs:
                    server: 10.59.164.111
                    path: /vol/scratch58/scratch.trt_llm_data
        """
    }

    def podConfig = [
        cloud: targetCloud,
        namespace: "sw-tensorrt",
        label: nodeLabel,
        yaml: """
            apiVersion: v1
            kind: Pod
            spec:
                qosClass: Guaranteed
                affinity:
                    nodeAffinity:
                        requiredDuringSchedulingIgnoredDuringExecution:
                            nodeSelectorTerms:
                            - matchExpressions:
                              - key: "tensorrt/taints"
                                operator: DoesNotExist
                              - key: "tensorrt/affinity"
                                operator: NotIn
                                values:
                                - "core"
                                - "qa_only"
                nodeSelector: ${selectors}
                imagePullSecrets:
                  - name: ${ARTIFACTORY_IMAGE_PULL_SECRET}
                containers:
                  ${containerConfig}
                    env:
                    - name: HOST_NODE_NAME
                      valueFrom:
                        fieldRef:
                          fieldPath: spec.nodeName
                    - name: TRTLLM_CI_RUNTIME_IMAGE
                      value: "${image}"
                    ${extraDeviceEnv}
                  ${serviceContainerConfig}
                  - name: jnlp
                    image: ${jnlpImage}
                    args: ['\$(JENKINS_SECRET)', '\$(JENKINS_NAME)']
                    resources:
                      requests:
                        cpu: '${jnlpCpuRequest}'
                        memory: ${jnlpMemory}
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '1'
                        memory: ${jnlpMemory}
                        ephemeral-storage: 25Gi
                qosClass: Guaranteed
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                ${llmModelVolume}
                ${pvcVolume}
                ${tolerations}
        """.stripIndent(),
    ]

    return podConfig
}

def echoNodeAndGpuInfo(pipeline, stageName)
{
    String hostNodeName = sh(script: '''
        if [ -n "$HOST_NODE_NAME" ]; then
            echo "$HOST_NODE_NAME"
        else
            hostname -f || hostname
        fi
    ''', returnStdout: true).trim()

    String gpuUuids = pipeline.sh(script: "nvidia-smi -q | grep \"GPU UUID\" | awk '{print \$4}' | tr '\n' ',' || true", returnStdout: true)
    pipeline.echo "HOST_NODE_NAME = ${hostNodeName} ; GPU_UUIDS = ${gpuUuids} ; STAGE_NAME = ${stageName}"
}

def runLLMDocBuild(pipeline, config, versionOverride="")
{
    // Step 1: cloning source code
    sh "pwd && ls -alh"
    sh "env | sort"
    // allow to checkout from forked repo, svc_tensorrt needs to have access to the repo, otherwise clone will fail
    trtllm_utils.checkoutSource(LLM_REPO, env.gitlabCommit, LLM_ROOT, true, true)
    // The docs read the version from the checkout, so set it to the version of the wheel.
    if (versionOverride) {
        withEnv(["TRTLLM_VERSION_OVERRIDE=${versionOverride}"]) {
            sh "cd ${LLM_ROOT} && python3 scripts/bump_version.py \"\${TRTLLM_VERSION_OVERRIDE}\""
        }
    }
    sh "mkdir TensorRT-LLM"
    sh "cp -r ${LLM_ROOT}/ TensorRT-LLM/src/"
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "git config --global --add safe.directory \"*\"")

    def llmPath = sh (script: "realpath .", returnStdout: true).trim()
    def llmSrc = "${llmPath}/TensorRT-LLM/src"

    // Step 2: download TRT-LLM tarfile
    def tarName = BUILD_CONFIGS[config][TARNAME]
    fetchBuildArtifact(pipeline, "${ARTIFACT_PATH}/${tarName}", "${llmPath}/${tarName}")
    sh "cd ${llmPath} && tar -zxf ${tarName}"
    // install python package
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${llmSrc} && pip3 install -r requirements-dev.txt")
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${llmPath} && pip3 install --force-reinstall --no-deps TensorRT-LLM/tensorrt_llm-*.whl")

    // Step 3: build doc
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "apt-get update && apt-get install -y doxygen python3-pip graphviz")

    def containerPATH = sh(script: "echo \${PATH}", returnStdout: true).replaceAll("\\s", "")
    if (!containerPATH.contains("/usr/local/bin:")) {
        echo "Prepend /usr/local/bin into \${PATH}"
        containerPATH = "/usr/local/bin:${containerPATH}"
    }
    containerPATH = containerPATH.replaceAll(':+$', '')
    withEnv(["PATH=${containerPATH}"]) {
        sh "env | sort"
        sh "rm -rf ${LLM_ROOT}/docs/build"
        trtllm_utils.llmExecStepWithRetry(
            pipeline,
            script: """
                cd ${LLM_ROOT}/docs && \
                pip3 install -r requirements.txt && \
                doxygen Doxygen && \
                export TRTLLM_DOCS_REQUIRE_IMPORT=1 && \
                export LD_LIBRARY_PATH=\$(python3 ../scripts/cuda_driver_stub.py) && \
                make html && \
                grep -Fq 'id="cmdoption-trtllm-bench-model"' build/html/commands/trtllm-bench.html && \
                grep -Fq 'id="cmdoption-trtllm-eval-model"' build/html/commands/trtllm-eval.html && \
                grep -Fq 'id="cmdoption-trtllm-serve-serve-port"' build/html/commands/trtllm-serve/trtllm-serve.html && \
                cd build/html && \
                touch .nojekyll
            """
        )
    }

    echo "Upload built html."
    sh "tar -czvf doc-html-preview.tar.gz  ${LLM_ROOT}/docs/build/html"
    uploadTestResult("doc-html-preview.tar.gz", "test-results")
}

def runLLMAgentFlowTest(pipeline, stageName)
{
    // agent-flow is a self-contained, pure-CPU sub-project: it needs neither a
    // GPU nor the TRT-LLM wheel, only its own dependencies (pure-Python wheels
    // declared in agent-flow/pyproject.toml).
    sh "pwd && ls -alh"
    trtllm_utils.checkoutSource(LLM_REPO, env.gitlabCommit, LLM_ROOT, false, true)
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "git config --global --add safe.directory \"*\"")

    def agentFlowRoot = "${LLM_ROOT}/agent-flow"

    // Install agent-flow with its test extras (pytest, pytest-asyncio) and the
    // runtime deps from pyproject.toml (claude-agent-sdk, openai-codex, ...).
    // These resolve from the container's default PyPI mirror.
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${agentFlowRoot} && pip3 install -e \".[test]\"")

    if (isInfraDryRun()) {
        // Keep the normal environment and reporting path, but replace product tests.
        sh """
            rm -rf "${agentFlowRoot}/tests" && \
            mkdir -p "${agentFlowRoot}/tests" && \
            printf '%s\\n' \
                'def test_infra_dry_run_placeholder():' \
                '    pass' \
                > "${agentFlowRoot}/tests/test_infra_dry_run_placeholder.py"
        """
    }

    sh "mkdir -p ${WORKSPACE}/${stageName}"

    // test_workflow_entrypoint_modules_run_without_import_warnings is deselected
    // because importing agent_flow.workflows.modeling_bringup runs a live skill
    // probe (a real Claude/Codex session) at module-import time, which stalls in
    // headless CI. This is a known agent-flow bug slated for an upstream fix;
    // remove the --deselect once that lands. The outer `timeout` guards against
    // the same probe stalling the whole stage in-process.
    def deselect = [
        "tests/test_examples.py::test_workflow_entrypoint_modules_run_without_import_warnings",
    ].collect { "--deselect ${it}" }.join(" ")
    // pytest writes the stage name into results.xml, also for a run that fails.
    // Do not rename the suite in a later step: that step does not run after a failure.
    sh """
        cd ${agentFlowRoot} && \
        timeout 1200 python3 -m pytest tests -v ${deselect} \
            -o junit_suite_name="${stageName}" \
            --junitxml=${WORKSPACE}/${stageName}/results.xml
    """
}

def generateTimeoutTestResultXml(pipeline, stageName) {
    def scriptPath = sh(
        script: "find -L . -name generate_timeout_xml.py | head -n 1 | xargs --no-run-if-empty realpath",
        returnStdout: true
    ).trim()
    if (!scriptPath) {
        // Without the script no results-timeout.xml is written, but the tests that did not
        // finish must still fail the stage.
        def hasUnfinished = sh(script: "grep -q '[^[:space:]]' '${stageName}/unfinished_test.txt'", returnStatus: true) == 0
        echo "generate_timeout_xml.py not found (source tree may have been cleaned up); skipping timeout XML generation" +
            (hasUnfinished ? ", but ${stageName}/unfinished_test.txt lists unfinished tests." : ".")
        return hasUnfinished
    }
    def curPath = sh(script: "realpath .", returnStdout: true).trim()
    def outputFilePath = "${curPath}/${stageName}/results-timeout.xml"
    def timeoutEvidencePath = timeoutEvidenceFile(stageName)
    sh """python3 ${scriptPath} --stage-name '${stageName}' --test-file-path 'unfinished_test.txt' --timeout-evidence-file '${timeoutEvidencePath}' --output-file '${outputFilePath}'"""
    return fileExists(outputFilePath)
}

def generateStageFailTestResultXml(stageName, subName, failureLog, resultPath) {
    String resultFiles = sh(script: "cd ${stageName} && ls -l ${resultPath} | wc -l", returnStdout: true).trim()
    echo "resultFiles: ${resultFiles}"
    if (resultFiles != "0") {
        return null
    }
    return """<?xml version="1.0" encoding="UTF-8"?><testsuites>
        <testsuite name="${stageName}" errors="0" failures="1" skipped="0" tests="1" time="1.00">
        <testcase name="${subName}" classname="${stageName}" time="1.0">
        <failure message="${failureLog}"> ${failureLog}
        </failure></testcase></testsuite></testsuites>"""
}

def transformMakoArgsToJson(optList) {
    def makoOpts = [:]
    def startedMakoOpts = false
    def param = null
    def value = null
    optList.each { val ->
        if (startedMakoOpts) {
            // Handle case where value is missing
            param = null
            value = null
            try {
                (param, value) = val.split("=")
            } catch (ArrayIndexOutOfBoundsException ex) {
                param = val.split("=")[0]
                value = null
            }

            // Try to convert nulls, booleans, and floats into the correct type
            if (value != null) {
                if (value.toLowerCase() == "none") {
                    echo "Converted mako param '${param}' value '${value}' to 'null'"
                    value = null
                } else if (value.toLowerCase() in ["true", "false"]) {
                    echo "Converted mako param '${param}' value '${value}' to Boolean '${value.toBoolean()}'"
                    value = value.toBoolean()
                }
            }
            makoOpts[(param)] = value
        }
        if (val.equals("Mako options:")) {
            startedMakoOpts = true
        }
    }

    def makoOptsJson = JsonOutput.toJson(makoOpts)

    // Print and return the Test DB Query as a JSON string
    echo "Test DB Mako opts: ${makoOptsJson}"
    return makoOptsJson
}

def getMakoOpts(getMakoScript, makoArgs=[]) {
    // We want to save a map for the Mako opts
    def makoOutput = ""

    // Echo the command
    // NOTE: We redirect stderr to stdout so that we can capture
    //  both stderr and stdout streams with the 'returnStdout' flag
    //  in sh command.
    def listMakoCmd = [
        "python3",
        getMakoScript,
        "--device 0"].join(" ")

    if (makoArgs) {
        def makoOptArgs = makoArgs.collect { "--mako-opt " + it }
        listMakoCmd += " " + makoOptArgs.join(" ")
    }
    // Add the withCredentials step to access gpu-chip-mapping file
    withCredentials([file(credentialsId: 'gpu-chip-mapping', variable: 'GPU_CHIP_MAPPING')]) {
        listMakoCmd = [listMakoCmd, "--chip-mapping-file ${GPU_CHIP_MAPPING}"].join(" ")
        listMakoCmd = [listMakoCmd, "2>&1"].join(" ")

        echo "Scripts to get Mako list, cmd: ${listMakoCmd}"

        // Capture the mako output, add timeout in case any hang
        LocalTimeout.run(this, 30, "Mako parameters") {
            makoOutput = sh(label: "Capture Mako Parameters", script: listMakoCmd, returnStdout: true)
        }
    }

    // Validate output
    assert makoOutput: "Mako opts not found - could not construct test db test list."

    // Split each line of mako output into a list
    def outputList = makoOutput.split("\n")

    def makoOptsJson = transformMakoArgsToJson(outputList)

    return makoOptsJson
}

def parseTaskConfigFromStageName(String stageName) {
    def taskConfig = null
    def matcher = (stageName =~ /([^-]+)(?:-(\d+)_GPUs)?(?:-(\d+)_Nodes)?/)
    if (matcher.find()) {
        taskConfig = [
            gpu: "${matcher.group(1)}",
            system_gpu_count: matcher.group(2) ?: "1", // Default to 1 if _GPUs not present
            node_count: matcher.group(3) ?: "1" // Default to 1 if _Nodes not present
        ]
    }
    return taskConfig
}

boolean isPostMergeStage(String stageName) {
    return stageName.contains("Post-Merge")
}

def getMakoArgsFromStageName(stageName, parseSysinfo=false) {
    def makoArgs = [isPostMergeStage(stageName) ? "stage=post_merge" : "stage=pre_merge"]
    // Determine the backend type based on keywords in stageName
    if (stageName.contains("-PyTorch-")) {
        // If stageName contains "-PyTorch-", add "backend=pytorch" to makoArgs
        // At this point, only tests with backend=pytorch or unspecified backend will be run
        makoArgs += ["backend=pytorch"]
    } else if (stageName.contains("-CPP-")) {
        // If stageName contains "-CPP-", add "backend=cpp" to makoArgs
        // At this point, only tests with backend=cpp or unspecified backend will be run
        makoArgs += ["backend=cpp"]
    } else if (stageName.contains("-Triton-")) {
        // If stageName contains "-Triton-", add "backend=triton" to makoArgs
        // At this point, only tests with backend=triton or unspecified backend will be run
        makoArgs += ["backend=triton"]
    } else if (stageName.contains("-FMHA-")) {
        // If stageName contains "-FMHA-", add "backend=fmha" to makoArgs
        // At this point, only tests with backend=fmha or unspecified backend will be run
        makoArgs += ["backend=fmha"]
    } else if (stageName.contains("-Generic-")) {
        // Generic stages select tests by marker expression rather than backend ownership.
        makoArgs += ["backend=generic"]
    } else {
        // If stageName does not contain "-PyTorch-", "-CPP-", "-Triton-", or "-FMHA-", do not add any backend
        // At this point, all tests will be run
        // For cases where backend is not specified in makoArgs, we will match all types of backends and tests without specified backend
    }
    if (stageName.contains("-DeepSeek-")) {
        makoArgs += ["auto_trigger=deepseek"]
    } else {
        makoArgs += ["auto_trigger=others"]
    }
    if (stageName.contains("-Ray-")) {
        // If stageName contains "-Ray-", add "orchestrator=ray" to makoArgs
        // At this point, only tests with orchestrator=ray or unspecified orchestrator will be run.
        // Mark tests with orchestrator=mpi to exclude them from Ray stage.
        makoArgs += ["orchestrator=ray"]
    } else {
        // Otherwise select tests with orchestrator=mpi or unspecified orchestrator
        makoArgs += ["orchestrator=mpi"]
    }

    if (parseSysinfo) {
        def taskConfig = parseTaskConfigFromStageName(stageName)
        if (taskConfig) {
            makoArgs += [
                "gpu=${taskConfig.gpu}",
                "system_gpu_count=${taskConfig.system_gpu_count}"
            ]
        }
    }

    return makoArgs
}

// Inspect the packaged parser without importing its GPU/runtime dependencies.
def packagedPytestSupportsCbts(String llmSrc) {
    return sh(returnStatus: true, script: """
        python3 - '${llmSrc}/tests/integration/defs/conftest.py' <<'CBTS_SUPPORT_PY'
import ast
from pathlib import Path
import sys
try:
    tree = ast.parse(Path(sys.argv[1]).read_text())
except (OSError, SyntaxError):
    sys.exit(1)
options = {
    arg.value
    for node in ast.walk(tree)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    and node.func.attr == 'addoption'
    for arg in node.args
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
}
sys.exit(0 if {'--cbts-test-list', '--cbts-shard-result'} <= options else 1)
CBTS_SUPPORT_PY
    """) == 0
}

// The trt-test-db that the tests of a build take, as the pinned requirement that pip is given:
// the version in the build's jenkins/ci_versions.properties, at ciVersionsPath. Artifacts built
// before ci_versions.properties existed (e.g. via reuse_build) lack the file; fall back to the
// version those artifacts were pinned to. The log says which of the two the version came from.
def trtTestDbRequirement(String ciVersionsPath)
{
    def found = fileExists(ciVersionsPath)
    def ciVersions = found
        ? readProperties(file: ciVersionsPath)
        : [TRT_TEST_DB_VERSION: "1.8.5+bc6df7"]
    // A String, so that it can be a key of a step's prefetched reads.
    def requirement = "trt-test-db==${ciVersions.TRT_TEST_DB_VERSION}".toString()
    echo "trtTestDbRequirement: ${requirement}, " +
         (found ? "from ${ciVersionsPath}" : "the fallback: there is no ${ciVersionsPath}")
    return requirement
}

def renderTestDB(pipeline, testContext, llmSrc, stageName, preDefinedMakoOpts=null, String clusterName=null, Map prefetched=null) {
    def makoOpts = preDefinedMakoOpts

    if (!makoOpts) {
        def makoArgs = getMakoArgsFromStageName(stageName)
        if (stageName.startsWith("CPU-")) {
            def cpuName = env.targetArch == AARCH64_TRIPLE ? "aarch64" : "x86_64"
            makoOpts = transformMakoArgsToJson(
                ["Mako options:"] + makoArgs + [
                    "system_gpu_count=0",
                    "cpu=${cpuName}",
                    "linux_distribution_name=ubuntu"
                ])
        } else {
            def scriptPath = "${llmSrc}/tests/integration/defs/sysinfo/get_sysinfo.py"
            makoOpts = getMakoOpts(scriptPath, makoArgs)
        }
    }

    // Log the resolved mako match on every render, tagged with stage+context.
    // transformMakoArgsToJson already echoes the bare JSON ("Test DB Mako opts:"),
    // but unlabeled and far upstream of the render; the preDefinedMakoOpts path
    // skips it entirely. This co-locates the match with the stage/context and the
    // "-> N tests" summary below under one greppable renderTestDB: prefix, so a
    // wrong-but-non-empty render (a stale/unexpected sysinfo value selecting the
    // wrong block) is diagnosable per stage, not just the "na"/empty cases.
    echo "renderTestDB: stage=${stageName} context=${testContext} mako match: ${makoOpts}"

    if (makoOpts.contains('"na"')) {
        // "na" is a sysinfo probe failure sentinel (see get_sysinfo.py). Blocks
        // conditioned on the failed property silently drop out of the render, so
        // even a non-empty list may be missing tests. Warn here, where every
        // sysinfo-based stage passes through, not just when the list ends up empty.
        echo "WARNING: renderTestDB: some sysinfo probes returned \"na\": ${makoOpts}. " +
             "Test-db blocks conditioned on those properties (e.g. linux_distribution_name: ubuntu*) " +
             "will NOT be selected."
    }
    def testDbRequirement = trtTestDbRequirement("${llmSrc}/jenkins/ci_versions.properties")
    if (prefetched == null) {
        // trt-test-db is an internal package: the helper signs in to its index and retries the
        // install.
        trtllm_utils.installFromTensorrtPypi(testDbRequirement, TENSORRT_PYPI_CREDENTIALS_ID, true)
    } else {
        // The caller made its reads before code from a wheel ran on this node, so nothing signs
        // in here. pip installs the wheel of trt-test-db that the caller downloaded, by its path
        // in the directory that the caller recorded under the requirement, so no index can
        // supply the package. The wheel's dependencies come from the index that the pipeline
        // sets (PIP_INDEX_URL).
        def testDb = prefetched[testDbRequirement]
        if (testDb == null) {
            error("renderTestDB: ${testDbRequirement} was not downloaded earlier in this step.")
        }
        trtllm_utils.llmExecStepWithRetry(pipeline, label: "Install ${testDbRequirement}",
            script: "pip3 install --no-input --ignore-installed '${testDb.file}/'*.whl")
    }
    // CBTS Layer 3: read the pre-built cbts_test_db/ tarball that the
    // orchestrator published (see getCbtsResult in L0_MergeRequest.groovy)
    // through the read helper, or take it from the reads that the caller made
    // earlier (prefetched). This avoids re-running main.py locally and
    // avoids passing large PR-diff payloads as Jenkins parameters (env vars).
    // If the read or the extraction fails or runs out of time, the override
    // directory will be absent below, the overrideYaml check will fail, and
    // renderTestDB falls back to the source test-db. An abort propagates, and
    // so does the expiry of a timeout that encloses the read.
    def cbts = isExtraStage(stageName, testFilter) ? null : testFilter[(CBTS_RESULT)]
    if (cbts != null && cbts.test_db_dir_override && cbts.cbts_test_db_artifact_path) {
        // Always re-fetch: a reused workspace may hold a stale cbts_test_db/ shadowing this build's YAMLs.
        def cbtsArchive = "${pipeline.pwd(tmp: true)}/cbts_test_db-${UUID.randomUUID().toString()}.tar.gz"
        // The read's time limit, and the time at which its timeout step is entered.
        def readMinutes = 10
        def readStartMs = null
        try {
            def status = null
            readStartMs = System.currentTimeMillis()
            timeout(time: readMinutes, unit: 'MINUTES') {
                status = fetchOrUsePrefetched(pipeline, prefetched, "${cbts.cbts_test_db_artifact_path}", cbtsArchive, "download-status")
            }
            if (status == 0) {
                sh "tar xzf '${cbtsArchive}' -C ${llmSrc}"
                echo "CBTS Layer 3: extracted cbts_test_db from artifact"
            } else {
                echo "CBTS Layer 3: artifact read failed (fetch_build_artifact.sh exited ${status}, " +
                     "see its message above); falling back to source test-db"
            }
        } catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e) {
            // Running out of the read's own time falls back like any failed read; user
            // aborts, upstream pipeline interruptions and the expiry of an enclosing
            // timeout must keep propagating.
            if (ownTimeoutExpired(e, readStartMs, readMinutes)) {
                echo "CBTS Layer 3: artifact read timed out after ${readMinutes} min; falling back to source test-db"
            } else {
                throw e
            }
        } catch (InterruptedException e) {
            throw e
        } catch (Exception e) {
            echo "CBTS Layer 3: artifact read failed " +
                 "(${e.class.simpleName}: ${e.message}); falling back to source test-db"
        } finally {
            sh "rm -f '${cbtsArchive}'"
        }
    }
    def testDBPath = "${llmSrc}/tests/integration/test_lists/test-db"
    if (cbts != null && cbts.test_db_dir_override) {
        def overrideYaml = "${llmSrc}/${cbts.test_db_dir_override}/${testContext}.yml"
        def overrideOk = sh(returnStdout: true, script: "test -s ${overrideYaml} && echo yes || echo no").trim()
        if (overrideOk == "yes") {
            testDBPath = "${llmSrc}/${cbts.test_db_dir_override}"
            echo "CBTS [${cbts.scope}]: rendering test list from filtered test-db at ${testDBPath}"
        } else {
            echo "CBTS [${cbts.scope}]: ${overrideYaml} missing/empty -- falling back to source test-db"
        }
    }
    def sourceTestDBPath = "${llmSrc}/tests/integration/test_lists/test-db"
    if (preserveCbtsShardScope() && testDBPath != sourceTestDBPath &&
            !packagedPytestSupportsCbts(llmSrc)) {
        echo "CBTS: packaged pytest lacks shard-intersection options; " +
             "using the original test list and shard assignment for ${stageName}"
        testDBPath = sourceTestDBPath
    }
    def testList = "${llmSrc}/${testContext}.txt"
    def testDBQueryCmd = [
        "trt-test-db",
        "-d",
        testDBPath,
        "--context",
        testContext,
        "--test-names",
        "--output",
        testList,
        "--match",
        "'${makoOpts}'"
    ].join(" ")

    sh "rm -f ${testList}.cbts"
    sh(label: "Render test list from test-db", script: testDBQueryCmd)
    if (preserveCbtsShardScope() && testDBPath != "${llmSrc}/tests/integration/test_lists/test-db") {
        // The source tree can belong to the test container's UID. Jenkins
        // writeFile runs as the agent UID, so create the companion in the same
        // container as trt-test-db instead of changing workspace permissions.
        sh(label: "Write CBTS companion in the test container", script: """
            python3 - '${testList}' '${testList}.cbts' <<'CBTS_PY'
from pathlib import Path
import sys
lines = Path(sys.argv[1]).read_text().splitlines()
cleaned = [line.replace('ISOLATION,', '').replace(',ISOLATION', '').replace(' ISOLATION', '').strip() for line in lines]
Path(sys.argv[2]).write_text('\\n'.join(cleaned))
CBTS_PY
        """)
        def sourceQuery = testDBQueryCmd.replace(
            "-d ${testDBPath}", "-d ${llmSrc}/tests/integration/test_lists/test-db")
        sh(label: "Render original test list for shard assignment", script: sourceQuery)
        echo "CBTS: ${stageName} preserves its original shard; filtering cases after pytest-split"
    }

    // Count non-empty lines, not newlines: trt-test-db writes the test names
    // with no trailing newline, so `wc -l` undercounts by one -- it reports 0
    // for a single-test render, which would trip the empty-list guard below
    // (and mis-report every stage's count by one). `grep -c .` is agnostic to
    // the missing terminator. It exits 1 for no matches (a legitimately empty
    // render -> count "0"); accept only that, so a read failure (exit 2:
    // missing file, unreadable, etc.) still aborts the step instead of being
    // silently masked.
    def testCount = sh(returnStdout: true, script: "grep -c . -- ${testList} || test \$? -eq 1").trim()
    def testDBLabel = fileExists("${testList}.cbts") ? "source (CBTS after sharding)" :
        (testDBPath != sourceTestDBPath ? "CBTS-narrowed [${cbts.scope}]" : "source")
    echo "renderTestDB: stage=${stageName} context=${testContext} test-db=${testDBLabel} dir=${testDBPath} -> ${testCount} tests"
    sh(script: "cat ${testList}")
    if (testCount == "0") {
        // An empty render is never legitimate here: every launched stage must
        // have tests (CBTS drops stages with an empty selection before launch).
        // Fail now with the match query rather than letting pytest --collect-only
        // exit 5 later with an unattributable "Test collection failed" message.
        def hint = makoOpts.contains('"na"') ?
            " Some sysinfo probes returned \"na\" (see the match JSON above); a broken probe" +
            " (e.g. the python 'distro' module missing) makes conditions like" +
            " linux_distribution_name: ubuntu* match nothing." : ""
        error("renderTestDB: rendered EMPTY test list for stage=${stageName} " +
              "context=${testContext} test-db=${testDBLabel}. Match query: ${makoOpts}.${hint}")
    }
    recordRenderedStageAttemptEstimate(pipeline, llmSrc, testList, stageName, testCount, clusterName)

    return testList
}

def getSSHConnectionPorts(portConfigFile, stageName)
{
    def type = stageName.split('-')[0]
    echo "The type is: ${type}"
    def fileContent = sh(script: "cat ${portConfigFile}", returnStdout: true).trim()

    // Get available VM port list from portConfigFile based on stage name (e.g. A10: [10022, 10023])
    def portList = []
    fileContent.split('\n').each { line ->
        def matcher = (line =~ /(.+?)=\[(.+?)\]/)
        if (matcher) {
            def key = matcher[0][1].replaceAll("\\s","")
            def values = matcher[0][2].replaceAll("\\s","").split(',').collect { it.replaceAll("\\s","") }
            if (key == type) {
                portList.addAll(values)
            }
        }
    }
    echo "Port List for ${type}: ${portList}"

    // Get current port usage status
    def portUsage = ""
    withCredentials([
        usernamePassword(credentialsId: 'tensorrt_llm_infra_debug_vm_01_credentials', usernameVariable: 'USERNAME', passwordVariable: 'PASSWORD'),
        string(credentialsId: 'DEBUG_HOST_NAME', variable: 'HOST_NAME')
        ]) {
        portUsage = sh(script: "ssh -v ${USERNAME}@${HOST_NAME} ${COMMON_SSH_OPTIONS} 'netstat -tuln'", returnStdout: true)
    }
    echo "Port Usage: ${portUsage}"

    // Get an available VM port
    def userPort = 0
    while (portList.size() > 0) {
        def randomIndex = (int)(Math.random() * portList.size())
        def curPort = portList[randomIndex].toInteger()
        if (!portUsage.contains(":${curPort}")) {
            userPort = curPort
            break
        }
        portList.remove(randomIndex)
    }

    if (userPort == 0) {
        echo "There is no available port for ${type}"
        return [0, 0]
    }

    echo "The chosen port is: ${userPort}"

    // Calculate autossh monitor port by subtracting 9000 from VM port (e.g. 10022 -> 1022)
    // If monitor port is already in use, randomly assign a value between 2000-3000
    def monitorPort = userPort - 9000
    while (portUsage.contains(":${monitorPort}")) {
        monitorPort = 2000 + (int)(Math.random() * 1000)
    }

    echo "The monitor port is: ${monitorPort}"

    return [userPort, monitorPort]
}

def mergeWaivesTxt(pipeline, llmSrc, stageName, Map prefetched=null) {
    try {
        fetchOrUsePrefetched(pipeline, prefetched, "${ARTIFACT_PATH}/waive_list/waives.txt", "waives.txt")
        if (!fileExists("waives.txt")) {
            error "There is no merged waives.txt file, use the default waives.txt."
        }
        sh "mv waives.txt ${llmSrc}/tests/integration/test_lists/waives.txt"
        echo "Download merged waives.txt successfully"
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "Failed to download merged waives.txt, use the default waives.txt. Error: ${e.message}"
    }
}

// Python handles waive rules and report formatting; Jenkins owns stage marking and interruptions.
boolean refreshFailedTestWaives(String llmSrc, String stageName, Map options = [:], Map prefetched = null) {
    if (isInfraDryRun() || !env.gitlabCommit) {
        return false
    }
    def status = null
    try {
        def auditDir = "${WORKSPACE}/${stageName}/waive_refresh"
        def initialWaives = "${auditDir}/initial_tot_waives.txt"
        sh "mkdir -p ${auditDir}"
        fetchOrUsePrefetched(this, prefetched,
            "${ARTIFACT_PATH}/waive_list/waives_TOT_initial_${env.gitlabCommit}.txt", initialWaives)
        withEnv([
            "WAIVE_REFRESH_SCRIPT=${llmSrc}/jenkins/scripts/refresh_test_waives.py",
            "WAIVE_REFRESH_STAGE=${stageName}",
            "WAIVE_REFRESH_OPTIONS=${JsonOutput.toJson(options)}",
        ]) {
            status = sh(label: 'Check failed tests against latest TOT waives', returnStatus: true,
                script: 'python3 "$WAIVE_REFRESH_SCRIPT" --jenkins')
        }
        if (!(status in [0, 1])) {
            echo "TOT waive refresh unavailable for ${stageName} (exit ${status}); keeping the original failure."
            return false
        }
        def report = readJSON(file: "${auditDir}/report.json", returnPojo: true).jenkins
        stage("[${stageName}] TOT Waive Result: ${report.summary}") {
            report.messages.each { message -> echo message }
            if (status == 1) {
                catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
                    error "Some test failures remain after the TOT waive check; keeping the original failure."
                }
            }
        }
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "TOT waive refresh details unavailable for ${stageName}: ${e.message}"
    }
    // Exit 0 means the XML reports were already rewritten, even if displaying details failed.
    return status == 0
}

/**
 * Append passes that previously succeeded for this commit + stage to the
 * stage's waives.txt as SKIPs, so the upcoming pytest run skips them.
 *
 * Two sources are merged:
 *
 *  1. OpenSearch records of prior pipeline runs for the same commit and
 *     stage (the historical mechanism). Populated only after a pipeline
 *     completes -- has nothing to say about the current run.
 *
 *  2. Tarballs uploaded by earlier attempts of the *current* build, when
 *     the infra-failure retry loop has fired. The current run's attempt 1
 *     uploads its (partial) results before the retry kicks off; this
 *     function downloads them with the read helper and extracts passes via
 *     test_rerun.py's extract_passed_tests mode. Closes the gap where a
 *     retry would otherwise re-run every test that already passed
 *     pre-failure. An attempt whose archive cannot be read or unpacked is
 *     skipped and marks the stage unstable; the other attempts are still
 *     reused.
 *
 * @param pipeline    The pipeline script, for the read helper.
 * @param llmSrc      Local TRT-LLM source root.
 * @param stageName   Stage name; both the OpenSearch query key and the
 *                    Artifactory artifact prefix (`results-${stageName}*`).
 * @param waivesTxt   Path to the stage's waives.txt; passes are appended
 *                    here with reason "SKIP (Reused from previous pipeline)".
 * @param postTag     This attempt's full tar suffix (e.g. ""
 *                    on attempt 1, "-attempt-2" on the first retry,
 *                    "-SubJob-RunTest-attempt-2" for a retried sub-job).
 *                    Used by priorAttemptTags() to enumerate earlier
 *                    attempts in this build.
 * @param prefetched  The earlier attempts' tarballs as the caller read them
 *                    before (see fetchOrUsePrefetched), or null to read them
 *                    here.
 */
def reusePassedTestResults(pipeline, llmSrc, stageName, waivesTxt, String postTag = "", Map prefetched = null) {
    try {
        def reusedTests = []
        def workDir = "${WORKSPACE}/${stageName}"
        sh "mkdir -p ${workDir}"

        // 1. OpenSearch lookup -- tests that PASSED in a previous pipeline run
        //    for this commit + sibling stage shards. CBTS and non-CBTS results
        //    are merged only at testcase granularity.
        def passedTestListFile = "${workDir}/passed_test_list.txt"
        def stageNamePattern = getTestReuseStagePattern(stageName)
        def queryStatus = sh(returnStatus: true, script: """
            python3 ${llmSrc}/jenkins/scripts/open_search_query.py \
            --commit-id ${env.gitlabCommit} \
            --stage-name-pattern '${stageNamePattern}' \
            --output-file ${passedTestListFile}
        """)
        // Exit code 3 indicates validated partial output from an incomplete query.
        if (queryStatus in [0, 3] && fileExists(passedTestListFile)) {
            if (queryStatus == 3) {
                echo "OpenSearch passed-test lookup incomplete; reusing only results from successful pages"
            }
            reusedTests += readFile(file: passedTestListFile).readLines().collect { it.trim() }.findAll { it }
        } else if (queryStatus != 0) {
            echo "OpenSearch passed-test lookup failed; ignoring DB reuse results and continuing with prior-attempt recovery"
        }

        // 2. Prior-attempt recovery -- tests that PASSED in an earlier attempt
        //    of THIS pipeline run before infra retry fired. Only runs if postTag
        //    decodes as a retry attempt (matches "...-attempt-N").
        def priorTags = priorAttemptTags(postTag)
        if (!priorTags.isEmpty()) {
            def priorXmls = []
            priorTags.each { priorTag ->
                def tarName = "results-${stageName}${priorTag}.tar.gz"
                def priorDir = "${workDir}/prior${priorTag.replace('-', '_')}"
                // FETCH_ABSENT is expected when an attempt died before its finally
                // block uploaded a tarball. Any other failure to read or unpack the
                // tarball skips only this attempt and marks the stage unstable, so
                // that it is visible without dropping the reuse found elsewhere.
                def failure = null
                try {
                    sh "mkdir -p ${priorDir}"
                    def status = fetchOrUsePrefetched(pipeline, prefetched, "${UPLOAD_PATH}/test-results/${tarName}",
                        "${priorDir}/${tarName}", "download-status")
                    if (status == FETCH_ABSENT) {
                        echo "Prior attempt artifact ${tarName} not present; skipping"
                    } else if (status != 0) {
                        failure = "fetch_build_artifact.sh exited ${status}, see its message above"
                    } else {
                        sh "cd ${priorDir} && tar -xzf ${tarName}"
                        // results.xml may live at ${stageName}/results.xml inside the
                        // tar, or at the tar's root depending on how it was packaged.
                        // Scan both. Also match superseded-results*.xml: a suppressed
                        // intermediate attempt renames its result XMLs with that prefix
                        // (so the build-level junit does not re-ingest the superseded
                        // attempt), but its PASSED tests are still valid to reuse here --
                        // extract_passed_tests only pulls the passing subset.
                        def xmlFiles = sh(returnStdout: true,
                                          script: "find ${priorDir} -maxdepth 4 \\( -name 'results*.xml' -o -name 'superseded-results*.xml' \\) 2>/dev/null | tr '\\n' ',' | sed 's/,\$//'").trim()
                        if (xmlFiles) {
                            priorXmls += xmlFiles.split(',') as List
                        }
                    }
                } catch (InterruptedException e) {
                    throw e
                } catch (Exception e) {
                    failure = e.toString()
                }
                if (failure != null) {
                    echo "Reading ${tarName}, the archive of an earlier attempt, failed (${failure}); " +
                        "its passed tests are not reused"
                    markStageUnstable("Could not read ${tarName} to reuse its passed tests.")
                }
            }
            if (!priorXmls.isEmpty()) {
                def priorPassedFile = "${workDir}/prior_attempt_passed.txt"
                sh """
                    python3 ${llmSrc}/jenkins/scripts/test_rerun.py \
                    extract_passed_tests \
                    --output-file ${priorPassedFile} \
                    --input-files ${priorXmls.join(',')}
                """
                if (fileExists(priorPassedFile)) {
                    def priorPasses = readFile(file: priorPassedFile).readLines().collect { it.trim() }.findAll { it }
                    if (!priorPasses.isEmpty()) {
                        echo "Reusing ${priorPasses.size()} passed test(s) from prior attempt(s): ${priorTags}"
                    }
                    reusedTests += priorPasses
                }
            }
        }

        // 3. Dedupe and append everything to waives.txt as SKIPs.
        reusedTests = reusedTests.unique()
        if (reusedTests.size() > 0) {
            def reusedTestsContent = reusedTests.collect { test ->
                "${test} SKIP (Reused from previous pipeline)"
            }.join('\n')

            echo "Reused tests:\n${reusedTestsContent}"

            sh(label: "Append Reused Tests", script: """
cat >> ${waivesTxt} << 'REUSED_TESTS_EOF'
${reusedTestsContent}
REUSED_TESTS_EOF
""")
            echo "Appended ${reusedTests.size()} reused tests to ${waivesTxt}"
        } else {
            echo "No reused tests found"
        }
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "Failed to add passed test list from previous pipeline run to the waives.txt. Error: ${e.message}"
    }
}

// The file name of a stage attempt's checkpoint, in the workspace and in this run's test-results/.
def checkpointFileName(String stageName, String postTag)
{
    return "results-${stageName}${postTag}-progress.tar.gz"
}

// Prepares the checkpoint watcher of a stage attempt, jenkins/scripts/progress_upload_watcher.sh,
// which the step that runs the attempt's tests starts in its background. Writes a netrc for
// artifactory.nvidia.com, the watcher's one target, into a new private directory of the current
// node and container, for the watcher to read and remove before the tests start. Returns that
// directory, for the caller to remove with removeCheckpointNetrc in a finally block, and the
// watcher's variables. When the netrc cannot be written, or the attempt is in
// CHECKPOINT_NETRC_WITHHELD, there is no netrc and no target, and the watcher prepares its
// checkpoints without uploading them.
def prepareCheckpointWatcher(pipeline, String stageName, String postTag)
{
    def progressTar = checkpointFileName(stageName, postTag)
    def watcherEnv = [
        "STAGE_NAME=${stageName}",
        "POST_TAG=${postTag}",
        "PROGRESS_TAR=${progressTar}",
        "PROGRESS_INTERVAL=${PROGRESS_UPLOAD_INTERVAL_SEC}",
        "TIMEOUT_EVIDENCE_FILE=${timeoutEvidenceFile(stageName)}",
    ]
    if ((stageName + postTag) in CHECKPOINT_NETRC_WITHHELD) {
        pipeline.echo("[PROGRESS-UPLOAD] ${stageName}: no checkpoint is uploaded in this step, whose " +
            "tests run without an Artifactory credential")
        return [netrcDir: "", env: watcherEnv]
    }
    def location = "aws"
    def netrcDir = ""
    try {
        netrcDir = pipeline.sh(label: "Create a directory for the checkpoint netrc", returnStdout: true,
            script: "mktemp -d /tmp/checkpoint-netrc.XXXXXX").trim()
        def netrcPath = "${netrcDir}/netrc"
        trtllm_utils.writeArtifactoryNetrc(netrcPath, location)
        String path = testResultsDirTarget("test-results") + progressTar
        // The watcher puts the status of a 401 or 403 in place of HTTPSTATUS.
        def rejected = artifactoryFailureMessage(location, path, "401", "deploy").toString()
            .replace("(HTTP 401)", "(HTTP HTTPSTATUS)")
        // The watcher gets its target and its netrc together, once the netrc is written.
        watcherEnv << "CHECKPOINT_REJECTED_${location}=${rejected}"
        watcherEnv << "CHECKPOINT_TARGETS=${location}=${LLM_ARTIFACTS_LOCATIONS[location].root}/${path}"
        watcherEnv << "CHECKPOINT_NETRC_FILE=${netrcPath}"
    } catch (InterruptedException e) {
        removeCheckpointNetrc(pipeline, netrcDir)
        throw e
    } catch (Exception e) {
        pipeline.echo("[PROGRESS-UPLOAD] ${stageName}: no checkpoint is uploaded in this step, since its netrc " +
            "could not be written: ${e}")
        removeCheckpointNetrc(pipeline, netrcDir)
        netrcDir = ""
    }
    return [netrcDir: netrcDir, env: watcherEnv]
}

// Shell text for the step that runs the tests, after it starts the watcher as WATCHER_PID: waits up
// to 30 seconds, while the watcher runs, for the watcher to remove its netrc, and then removes the
// netrc's directory itself, so that the tests never start beside the netrc.
def checkpointNetrcWait(String netrcDir)
{
    if (!netrcDir) {
        return ""
    }
    return """
        netrc_wait=0
        while [ -e '${netrcDir}' ] && [ \$netrc_wait -lt 30 ] && kill -0 \$WATCHER_PID 2>/dev/null; do
            sleep 1
            netrc_wait=\$((netrc_wait + 1))
        done
        rm -rf '${netrcDir}'
    """
}

// Removes the directory that prepareCheckpointWatcher wrote the netrc into, unless the watcher and
// the step that ran the tests already have. A failure other than an interruption is logged.
def removeCheckpointNetrc(pipeline, String netrcDir)
{
    if (!netrcDir) {
        return
    }
    try {
        pipeline.sh(label: "Remove the checkpoint netrc", script: "rm -rf '${netrcDir}'")
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        pipeline.echo("[PROGRESS-UPLOAD] could not remove the checkpoint netrc ${netrcDir}: ${e}")
    }
}

// Sends one request with curl and returns its HTTP status, or "000" when no response arrived. curl
// takes the credentials for the request's host from netrcPath, so no secret is on its command line.
def artifactoryRequestStatus(pipeline, String method, String url, String netrcPath)
{
    def status = ""
    pipeline.withEnv([
        "ARTIFACTORY_REQUEST_METHOD=${method}",
        "ARTIFACTORY_REQUEST_URL=${url}",
        "ARTIFACTORY_REQUEST_NETRC=${netrcPath}",
    ]) {
        // -q must come first: it keeps curl from reading a curlrc, which could turn on output that
        // shows the Authorization header.
        status = pipeline.sh(label: "Artifactory ${method}", returnStdout: true, script: '''
            set +x
            curl -q -sS -o /dev/null -w '%{http_code}' --retry 2 --max-time 300 \
                --netrc-file "$ARTIFACTORY_REQUEST_NETRC" --request "$ARTIFACTORY_REQUEST_METHOD" \
                "$ARTIFACTORY_REQUEST_URL" || true
        ''').trim()
    }
    return status
}

// Deletes the checkpoint of a stage attempt on artifactory.nvidia.com, whether or not the
// checkpoint watcher uploaded one, since the watcher keeps its record in the stage's workspace;
// without a checkpoint the location answers 404. The attempt calls it once its final archive is
// uploaded. It runs where no test runs: in the container named containerName (a pod stage's jnlp
// container), or in the current one on a Slurm stage's dispatcher pod. Its netrc is in a
// temporary directory of that container outside the workspace, which a pod's test container
// mounts too. A failed delete is logged and never fails or marks the stage; a checkpoint left
// behind goes with the rest of the build's outputs. A second call for the same attempt does
// nothing.
def deleteProgressArtifact(pipeline, String stageName, String postTag, String containerName = "")
{
    if (!CHECKPOINT_DELETED.add(stageName + postTag)) {
        return
    }
    def location = "aws"
    def checkpointPath = "${UPLOAD_PATH}/test-results/${checkpointFileName(stageName, postTag)}"
    def deleteCheckpoint = {
        def netrcDir = ""
        try {
            netrcDir = pipeline.sh(label: "Create a directory for the Artifactory netrc", returnStdout: true,
                script: "mktemp -d /tmp/checkpoint-delete.XXXXXX").trim()
            def netrcPath = "${netrcDir}/netrc-${location}"
            trtllm_utils.writeArtifactoryNetrc(netrcPath, location)
            def deletePath = trtllm_utils.llmArtifactsLocalRepoPath(location, checkpointPath)
            def status = artifactoryRequestStatus(pipeline, "DELETE",
                "${LLM_ARTIFACTS_LOCATIONS[location].root}/${deletePath}", netrcPath)
            if (status in ["200", "204"]) {
                echo "[PROGRESS-UPLOAD] ${stageName}: deleted the checkpoint on ${location}: ${deletePath}"
            } else if (status == "404") {
                echo "[PROGRESS-UPLOAD] ${stageName}: no checkpoint on ${location}"
            } else {
                echo "[PROGRESS-UPLOAD] ${stageName}: checkpoint delete on ${location} failed (non-fatal): " +
                    artifactoryFailureMessage(location, deletePath, status, "delete")
            }
        } finally {
            if (netrcDir) {
                pipeline.sh(label: "Remove Artifactory netrc", script: "rm -rf '${netrcDir}'")
            }
        }
    }
    try {
        if (containerName) {
            pipeline.container(containerName) {
                deleteCheckpoint()
            }
        } else {
            deleteCheckpoint()
        }
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "[PROGRESS-UPLOAD] ${stageName}: checkpoint delete failed (non-fatal): ${e}"
    }
}

/**
 * Decode a postTag into the postTags used by prior attempts of the same
 * stage in this build.
 *
 * The retry runners compose postTag from two retry layers:
 *   - runKubernetesPodWithInfraRetry (outer K8s pod retry) contributes
 *     ``"-pod-${P}"`` for outer attempt P>=2 (and ``""`` for P=1).
 *   - runLLMTestlistOnSlurm (inner SLURM retry) appends ``"-attempt-${I}"``
 *     for inner attempt I>=2 (and ``""`` for I=1).
 * The two suffixes nest: full postTag = ``${base}${outerTag}${innerSuffix}``
 * where base is the caller-supplied prefix (e.g. ``""`` or
 * ``"-SubJob-RunTest"``). The ``-pod-`` and ``-attempt-`` separators are
 * distinct so the nested form is unambiguous.
 *
 * This function inverts that composition to enumerate the postTags of
 * earlier attempts so reusePassedTestResults() can locate their uploaded
 * tarballs.
 *
 * Returns an empty list when ``postTag`` does not encode a retry — either
 * attempt 1 of attempt 1 (``postTag == ""``), or a caller-supplied tag that
 * never went through the retry loop (e.g. ``"-SubJob-RunTest"``).
 *
 * For nested cases we don't know how many inner attempts each prior outer
 * pod attempt completed, so we over-enumerate up to SLURM_INFRA_RETRY_MAX+1;
 * reusePassedTestResults skips the attempts whose tarball is absent.
 *
 * Examples (with default SLURM_INFRA_RETRY_MAX=2):
 *
 *   ""                            -> []
 *   "-attempt-2"                  -> [""]
 *   "-attempt-3"                  -> ["", "-attempt-2"]
 *   "-pod-2"                      -> ["", "-attempt-2", "-attempt-3"]
 *   "-pod-2-attempt-2"            -> ["", "-attempt-2", "-attempt-3", "-pod-2"]
 *   "-SubJob-RunTest"             -> []
 *   "-SubJob-RunTest-pod-2"       -> ["-SubJob-RunTest", "-SubJob-RunTest-attempt-2", "-SubJob-RunTest-attempt-3"]
 *
 * @param postTag the current attempt's full tar suffix.
 * @return List of postTag strings, ordered oldest-attempt-first.
 */
@NonCPS
def priorAttemptTags(String postTag) {
    if (!postTag) return []
    // Peel "-attempt-N" suffix (inner SLURM retry counter) if present.
    String remaining = postTag
    Integer innerAttempt = null
    def mInner = remaining =~ /^(.*)-attempt-(\d+)$/
    if (mInner.matches()) {
        innerAttempt = (mInner[0][2] as Integer)
        remaining = mInner[0][1]
    }
    // Peel "-pod-P" suffix (outer K8s retry counter) if present.
    Integer podAttempt = null
    def mPod = remaining =~ /^(.*)-pod-(\d+)$/
    if (mPod.matches()) {
        podAttempt = (mPod[0][2] as Integer)
        remaining = mPod[0][1]
    }
    String base = remaining
    if (innerAttempt == null && podAttempt == null) return []   // no retry encoded
    int outerN = podAttempt ?: 1
    int innerN = innerAttempt ?: 1
    int maxInner = SLURM_INFRA_RETRY_MAX + 1
    def priors = []
    // Earlier outer attempts (1..outerN-1) with all possible inner attempts.
    for (int p = 1; p < outerN; p++) {
        String podSuffix = (p == 1) ? "" : "-pod-${p}"
        priors << "${base}${podSuffix}".toString()                          // inner attempt 1
        for (int i = 2; i <= maxInner; i++) {
            priors << "${base}${podSuffix}-attempt-${i}".toString()
        }
    }
    // Current outer attempt's earlier inner attempts (1..innerN-1).
    String thisPodSuffix = (outerN == 1) ? "" : "-pod-${outerN}"
    if (innerN > 1) {
        priors << "${base}${thisPodSuffix}".toString()                      // inner attempt 1
        for (int i = 2; i < innerN; i++) {
            priors << "${base}${thisPodSuffix}-attempt-${i}".toString()
        }
    }
    return priors
}

// Preserve the final exception for the outer classifier and retry boundary.
def runPytestStage(String stageName, Closure body) {
    stage("[${stageName}] Run Pytest") {
        try {
            body()
        } catch (Throwable e) {
            catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
                throw e
            }
            throw e
        }
    }
}

def runLLMTestlistOnPlatformImpl(pipeline, platform, testList, config=VANILLA_CONFIG, stageName="Undefined", splitId=1, splits=1, skipInstallWheel=false, String postTag="", boolean useClusterDurations=false, Map retryContext=null, String prefetchedPackage="", Map prefetchedReads=null)
{
    // Step 1: create LLM_ROOT dir and clean up the workspace
    def llmRootConfig = "${LLM_ROOT}${config}"
    sh """
        env | sort
        pwd && ls -alh
        rm -rf ./*
        mkdir ${llmRootConfig}
        ls -alh ${env.WORKSPACE}
        ls -alh ${env.WORKSPACE_TMP}
    """
    clearTimeoutEvidence(stageName)

    def llmPath = sh (script: "realpath ${llmRootConfig}", returnStdout: true).trim()
    def llmSrc = "${llmPath}/TensorRT-LLM/src"
    echoNodeAndGpuInfo(pipeline, stageName)

    // Step 2: run tests
    stage ("Setup Environment")
    {
        // Random sleep to avoid resource contention
        sleep(10 * Math.random())
        sh "curl ifconfig.me || true"
        sh "nproc && free -g && hostname"
        echoNodeAndGpuInfo(pipeline, stageName)
        sh "cat ${MODEL_CACHE_DIR}/README"
        if (stageName.startsWith("CPU-")) {
            sh "ln -s /usr/local/cuda/compat/lib.real /usr/local/cuda/compat/lib"
        } else {
            sh "nvidia-smi && nvidia-smi -q && nvidia-smi topo -m"
        }
        sh "df -h"

        // setup HF_HOME to cache model and datasets
        // init the huggingface cache from nfs, since the nfs is read-only, and HF_HOME needs to be writable, otherwise it will fail at creating file lock
        sh "mkdir -p ${HF_HOME} && ls -alh ${HF_HOME}"
        // The package sanity tests load their models from LLM_MODELS_ROOT and read nothing
        // from the Hugging Face cache, which holds datasets.
        if (!stageName.contains("PackageSanityCheck")) {
            trtllm_utils.llmExecStepWithRetry(pipeline, script: "rsync -r ${MODEL_CACHE_DIR}/hugging-face-cache/ ${HF_HOME}/ && ls -lh ${HF_HOME}")
        }
        sh "df -h"

        // install package
        sh "env | sort"
        sh "which python3"
        sh "python3 --version"

        sh "rm -rf results-${stageName}.tar.gz ${stageName}/*"
        // Inside a fat sqsh (SLURM agent) TRT-LLM is pre-extracted at /opt/trtllm-fat/TensorRT-LLM
        // (or legacy /tmp/TensorRT-LLM); symlink it to skip the ~2-min download.
        def tarName = BUILD_CONFIGS[config][TARNAME]
        // trtllm_installed.txt is written only by fat_build_inline.sh, distinguishing
        // a pre-baked fat sqsh from a base image that merely has a leftover tree.
        def fatRoot = sh(
            script: "if [ -f /opt/trtllm-fat/trtllm_installed.txt ] && [ -d /opt/trtllm-fat/TensorRT-LLM ]; then echo /opt/trtllm-fat; elif [ -f /tmp/trtllm_installed.txt ] && [ -d /tmp/TensorRT-LLM ]; then echo /tmp; fi",
            returnStdout: true
        ).trim()
        def isFatSqsh = !fatRoot.isEmpty()
        if (isFatSqsh) {
            sh "ln -sfn ${fatRoot}/TensorRT-LLM ${llmPath}/TensorRT-LLM"
            // Resolve to real path so pytest --rootdir doesn't produce ../../../ node IDs.
            llmSrc = sh(script: "realpath ${llmPath}/TensorRT-LLM/src", returnStdout: true).trim()
        } else if (prefetchedPackage) {
            // The caller read the package before code from a wheel ran on this node, while the
            // read's credential could still be bound. Only a path passed in is used, so a package
            // left behind in a reused workspace is never picked up.
            sh "cd ${llmPath} && tar -zxf '${prefetchedPackage}'"
        } else {
            def llmTarArtifactPath = boltedTarArtifactPath(pipeline, config, tarName)
            LocalTimeout.run(pipeline, 30, "package download") {
                fetchBuildArtifact(pipeline, llmTarArtifactPath, "${llmPath}/${tarName}")
            }
            sh "cd ${llmPath} && tar -zxf ${tarName}"
        }

        // install python package
        // isFatSqsh: deps and wheel are pre-baked in the fat sqsh — skip all installs.
        // skipInstallWheel: wheel already installed externally (e.g. K8s sanity check
        //   pre-installs a platform-specific wheel) — install deps but skip the wheel.
        timeout(time: 60, unit: 'MINUTES') {
            if (!isFatSqsh) {
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${llmSrc} && pip3 install -r requirements-dev.txt")
                // SMG's generated package remains an opt-in dependency. OpenEngine's
                // private bindings and grpcio dependency are part of the base package.
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${llmSrc} && pip3 install -r requirements-grpc-smg.txt")
            }
            if (stageName.contains("-Ray-")) {
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "pip3 install ray[default]==2.55.1")
            }
            if (!isFatSqsh && !skipInstallWheel) {
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${llmPath} && pip3 install --force-reinstall --no-deps TensorRT-LLM/tensorrt_llm-*.whl")
            }
            if (isModelExpressStage(stageName)) {
                // The wheel goes in with --no-deps above, so its `mx` extra never
                // applies. nixl comes from the image (install_nixl.sh).
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "pip3 install modelexpress==${MODEL_EXPRESS_VERSION}")
            }
        }

        trtllm_utils.llmExecStepWithRetry(pipeline, script: "git config --global --add safe.directory \"*\"")
    }

    if (testFilter[(DEBUG_MODE)]) {
        stage("Interactive Debug Session")
        {
            testFilter[(DEBUG_MODE)] = false

            sh """
                echo 'Port 22' >> /etc/ssh/sshd_config
                echo 'PermitRootLogin yes' >> /etc/ssh/sshd_config
                echo 'PasswordAuthentication yes' >> /etc/ssh/sshd_config
                echo 'PubkeyAuthentication yes' >> /etc/ssh/sshd_config
                echo 'AllowTcpForwarding yes' >> /etc/ssh/sshd_config
                echo 'GatewayPorts yes' >> /etc/ssh/sshd_config
                cat /etc/ssh/sshd_config
            """

            sh "service ssh restart"
            sh "service ssh status"

            sh "ssh-keygen -t rsa -b 2048 -f ~/.ssh/id_rsa -N '' -q"

            sh """
                chmod 700 ~/.ssh
                chmod 400 ~/.ssh/id_rsa
                touch ~/.ssh/authorized_keys
                chmod 600 ~/.ssh/authorized_keys
            """

            // Write env variables to a file
            sh 'env | sort | sed -E \'s/^([^=]+)=(.*)$/export \\1="\\2"/\' > debug_env.sh'
            sh "cat debug_env.sh"

            // The portConfig file is in the VM
            def portConfigFilePath = "/root/.ssh/ports_config.txt"

            withCredentials([
                usernamePassword(credentialsId: 'tensorrt_llm_infra_debug_vm_01_credentials', usernameVariable: 'USERNAME', passwordVariable: 'PASSWORD'),
                string(credentialsId: 'DEBUG_HOST_NAME', variable: 'HOST_NAME')
                ]) {
                sh "sshpass -p ${PASSWORD} -v ssh ${USERNAME}@${HOST_NAME} ${COMMON_SSH_OPTIONS} 'cat >> ~/.ssh/authorized_keys' < ~/.ssh/id_rsa.pub"
                sh "ssh -v ${USERNAME}@${HOST_NAME} ${COMMON_SSH_OPTIONS} 'echo \"\" > ~/.ssh/known_hosts && cat ~/.ssh/id_rsa.pub' >> ~/.ssh/authorized_keys"
                sh "ssh -v ${USERNAME}@${HOST_NAME} ${COMMON_SSH_OPTIONS} 'cat ~/.ssh/ports_config.txt' >> ${portConfigFilePath}"

                def (int userPort, int monitorPort) = getSSHConnectionPorts(portConfigFilePath, stageName)
                if (userPort == 0) {
                    echo "Fail to setup an interactive debug session and exit the debug mode."
                    testFilter[(DEBUG_MODE)] = false
                    return
                }

                sh "ssh -f ${COMMON_SSH_OPTIONS} -L 1111:127.0.0.1:${monitorPort} -R ${monitorPort}:127.0.0.1:1112 -NR ${userPort}:localhost:22 ${USERNAME}@${HOST_NAME}"
                sh "autossh -fNR ${userPort}:localhost:22 ${USERNAME}@${HOST_NAME}"
                sh "ps aux | grep ssh"
                try {
                    timeout(time: 2, unit: 'HOURS') {
                        input message: "Pause 2 hours for Pre-Debug. Please type 'ssh root@${HOST_NAME} -p ${userPort}' on the CLI to create the connection. Please press the button to proceed when you finish debugging."
                    }
                } catch (InterruptedException e) {
                    echo "Pre-debug session was interrupted by user or timeout"
                    currentBuild.result = 'ABORTED'
                    error("Pipeline aborted during pre-debug session")
                } catch (Exception e) {
                    echo "An error occurred during pre-debug session: ${e.message}"
                    currentBuild.result = 'FAILURE'
                    error("Error in pre-debug session: ${e.message}")
                }
            }

            testFilter[(DEBUG_MODE)] = true
        }
    }

    runPytestStage(stageName)
    {
        def runTestsExitCode = 0
        def runTestsError = null
        boolean agentLossWins = true
        def infraDryRun = isInfraDryRun()
        if (infraDryRun) {
            testList = INFRA_DRY_RUN_TEST_CONTEXT
            splitId = 1
            splits = 1
        }

        // When useClusterDurations is set, use a per-cluster durations file keyed on
        // partition.clusterName (e.g. "oci-hsg", "dlcluster").  This lets each cluster
        // build its own timing baseline so sharding is not skewed by timings collected
        // on different hardware.  Falls back to the shared .test_durations when unset.
        String clusterNameForDurations = null
        def clusterDurationsPath = ""
        if (useClusterDurations) {
            def partition = SlurmConfig.resolvePlatform(platform)
            def clusterKey = partition.clusterName.replaceAll('[^a-zA-Z0-9]', '_')
            clusterNameForDurations = clusterKey
            clusterDurationsPath = "${llmSrc}/tests/integration/defs/.test_durations_${clusterKey}"
        }

        def testDBList = renderTestDB(pipeline, testList, llmSrc, stageName, null, clusterNameForDurations, prefetchedReads)
        def waivesFilePath = infraDryRun
            ? "${llmSrc}/infra_dry_run_waives.txt"
            : "${llmSrc}/tests/integration/test_lists/waives.txt"

        if (infraDryRun) {
            sh ": > ${waivesFilePath}"
        } else {
            // Download and Merge waives.txt
            mergeWaivesTxt(pipeline, llmSrc, stageName, prefetchedReads)

            // Add passed test list from previous pipeline run to the waives.txt
            if (testFilter[(REUSE_TEST)] != false) {
                reusePassedTestResults(pipeline, llmSrc, stageName, waivesFilePath, postTag, prefetchedReads)
            }
        }

        def cppTestTarArtifactPath = cppTestArtifactPath(config, stageName)
        if (cppTestTarArtifactPath) {
            def cppTestArchive = "${llmPath}/cpp-tests.tar.gz"
            LocalTimeout.run(pipeline, 30, "cpp test download") {
                fetchBuildArtifact(pipeline, cppTestTarArtifactPath, cppTestArchive)
            }
            sh "tar -zxf '${cppTestArchive}' -C '${llmSrc}'"
        }

        // Test Coverage
        def TRTLLM_WHL_PATH = sh(returnStdout: true, script: "pip3 show tensorrt_llm | grep Location | cut -d ' ' -f 2").replaceAll("\\s","")
        sh "echo ${TRTLLM_WHL_PATH}"
        def coverageConfigFile = "${llmSrc}/${stageName}/.coveragerc"
        sh "mkdir -p ${llmSrc}/${stageName} && touch ${coverageConfigFile}"
        // CBTS stages render coveragerc.template; all other stages leave the rcfile empty (no coverage). Keep in sync with the SLURM branch.
        if (isCbtsStage(stageName)) {
            // K8s runner knows TRTLLM_WHL_PATH here, so all placeholders are substituted at controller time (no worker-side sed).
            sh """
                mkdir -p ${WORKSPACE}/${stageName}
                cp ${llmSrc}/jenkins/scripts/cbts/cbts/coverage/collection/coveragerc.template ${coverageConfigFile}
                sed -i \\
                    -e 's|@TRTLLM_WHEEL_PATH@|${TRTLLM_WHL_PATH}|g' \\
                    -e 's|@JOB_WORKSPACE@|${WORKSPACE}/${stageName}|g' \\
                    -e 's|@STAGE_NAME@|${stageName}|g' \\
                    ${coverageConfigFile}
                cat ${coverageConfigFile}
            """
        }
        echoNodeAndGpuInfo(pipeline, stageName)

        // Allocate a unique port section for this container to avoid port conflicts
        def hostNodeName = getHostNodeName()
        def containerPortStart = getStartingPortForHost(hostNodeName, stageName)
        def containerPortNum = GlobalState.PORT_SECTION_SIZE
        def uploadPath = UPLOAD_PATH.replaceFirst("sw-tensorrt-generic/llm-artifacts/LLM/", "")

        def extraArgs = []
        if (ENABLE_UPLOAD_TEST_RESULTS && !testFilter[(DETAILED_LOG)]) {
            extraArgs += [
                "--capture=fd",
                "--s3-upload-path=${uploadPath}/${stageName}",
                "--s3-upload-mode=deferred",
            ]
        }
        def pytestCommand = getPytestBaseCommandLine(
            llmSrc,
            stageName,
            waivesFilePath,
            "${WORKSPACE}/${stageName}",
            coverageConfigFile,
            "",  // pytestUtil
            extraArgs,  // S3 upload args; test-list/durations handled by run_tests.py
            containerPortStart,
            containerPortNum
        )

        // Single-quote for the shell; the command itself carries single-quoted args.
        def pytestBaseCmdArg = "'" + pytestCommand.join(" ").replace("'", "'\\''") + "'"
        // Passed separately so run_tests.py also narrows its --collect-only step.
        def pytestTargetArgs = getInfraDryRunPytestTargets(testDBList).collect { "--pytest-target ${it}" }.join(" ")

        def containerPIP_LLM_LIB_PATH = sh(script: "pip3 show tensorrt_llm | grep \"Location\" | awk -F\":\" '{ gsub(/ /, \"\", \$2); print \$2\"/tensorrt_llm/libs\"}'", returnStdout: true).replaceAll("\\s","")
        def containerLD_LIBRARY_PATH = sh(script: "echo \${LD_LIBRARY_PATH}", returnStdout: true).replaceAll("\\s","")
        if (!containerLD_LIBRARY_PATH.contains("${containerPIP_LLM_LIB_PATH}:")) {
            echo "Prepend ${containerPIP_LLM_LIB_PATH} into \${LD_LIBRARY_PATH}"
            containerLD_LIBRARY_PATH = "${containerPIP_LLM_LIB_PATH}:${containerLD_LIBRARY_PATH}"
        }
        containerLD_LIBRARY_PATH = containerLD_LIBRARY_PATH.replaceAll(':+$', '')
        def testEnvironment = ["LD_LIBRARY_PATH=${containerLD_LIBRARY_PATH}"]
        if (infraDryRun) {
            testEnvironment += ["stageName=${stageName}"]
        }
        withEnv(testEnvironment) {
            withCredentials([
                string(credentialsId: 'TRTLLM_HF_TOKEN', variable: 'HF_TOKEN'),
                string(credentialsId: 'svc_tensorrt-swift-stack-key', variable: 'S3_SECRET_KEY'),
                string(credentialsId: 'llm_evaltool_repo_url', variable: 'EVALTOOL_REPO_URL')
            ]) {
                sh "env | sort"

                // Signatures can contain single quotes (e.g. 'cicc' died), so escape them.
                def failSignaturesArg = "'" + trtllm_utils.getFailSignaturesList().join(",").replace("'", "'\\''") + "'"

                // One watcher covers collection, regular, isolated and rerun sessions.
                // Only the final snapshot requires the merged results.xml.
                def watcher = prepareCheckpointWatcher(pipeline, stageName, postTag)
                try {
                    withEnv(watcher.env + [
                        "TIMEOUT_XML_SCRIPT=${llmSrc}/jenkins/scripts/generate_timeout_xml.py",
                        "PROGRESS_DONE_FILE=${WORKSPACE}/.pytest-done-${stageName}",
                        "LABEL_PREFIX=checkpoint",
                        "FINAL_LABEL=final snapshot",
                        "FINAL_REQUIRES=${WORKSPACE}/${stageName}/results.xml",
                    ]) {
                        sh """
                            set +e
                            rm -rf '${stageName}/'
                            rm -f "\$PROGRESS_DONE_FILE"
                            bash '${llmSrc}/jenkins/scripts/progress_upload_watcher.sh' &
                            WATCHER_PID=\$!
                            ${checkpointNetrcWait(watcher.netrcDir)}
                            cd '${llmSrc}/tests/integration/defs'
                            python3 ${llmSrc}/jenkins/scripts/run_tests.py \\
                                --test-db-list ${testDBList} \\
                                --splits ${splits} \\
                                --group ${splitId} \\
                                --pytest-base-cmd ${pytestBaseCmdArg} \\
                                ${pytestTargetArgs} \\
                                --stage-name ${stageName} \\
                                --output-dir ${WORKSPACE}/${stageName} \\
                                --working-dir ${llmSrc}/tests/integration/defs \\
                                --fail-signatures ${failSignaturesArg} \\
                                ${clusterDurationsPath ? "--durations-path=${clusterDurationsPath}" : ''}
                            rc=\$?
                            touch "\$PROGRESS_DONE_FILE" || kill -s USR1 \$WATCHER_PID 2>/dev/null
                            wait \$WATCHER_PID
                            exit \$rc
                        """
                    }
                } catch (InterruptedException e) {
                    runTestsError = e
                    throw e
                } catch (Exception e) {
                    runTestsError = e
                    runTestsExitCode = shStepExitCode(e)
                    agentLossWins = !(runTestsExitCode in [
                        RUN_TESTS_EXIT_TESTS_FAILED, RUN_TESTS_EXIT_TESTS_NOT_RERUN])
                    if (runTestsExitCode == null) {
                        throw e
                    }
                    // Timeout records of every pytest session run_tests.py ran, for the
                    // timeout XML generated below.
                    collectOriginatingStepTimeoutEvidence(pipeline, e, stageName)
                } finally {
                    preservePrimaryFailure(runTestsError, agentLossWins) {
                        removeCheckpointNetrc(pipeline, watcher.netrcDir)
                    }
                }
                if (runTestsExitCode != 0) {
                    // Turn "[${stageName}] Run Pytest" red now; the terminal error is
                    // raised below, after the rerun report is uploaded.
                    catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE') {
                        error "run_tests.py exited with code ${runTestsExitCode}, please check the test report."
                    }
                }
                if (ENABLE_UPLOAD_TEST_RESULTS && !testFilter[(DETAILED_LOG)]) {
                    sh """
                        python3 ${llmSrc}/tests/test_common/s3_output.py \
                            --drain-spool "${WORKSPACE}/${stageName}" || true
                    """
                }
            }

            // CBTS coverage liveness signal: log this stage's touch counts (no artifacts); never fails the stage (|| true).
            if (isCbtsStage(stageName)) {
                sh """
                    cd ${WORKSPACE}/${stageName} && \
                    PYTHONPATH=${llmSrc}/jenkins/scripts/cbts \
                    python3 -m cbts.command coverage collection pystart-report \
                        --glob '.cbtscov.${stageName}*' || true
                """
            }
        }

        // Upload the rerun report that run_tests.py generated
        preservePrimaryFailure(runTestsError, agentLossWins) {
            if (fileExists("${WORKSPACE}/${stageName}/rerun_results.html")) {
                trtllm_utils.uploadArtifacts(
                    "${WORKSPACE}/${stageName}/rerun_results.html",
                    "${testResultsDirTarget('rerun_reports')}${stageName}_rerun_results.html",
                    "aws"
                )
                echo "Test rerun report: ${trtllm_utils.llmArtifactsBrowseUrl('aws', "${UPLOAD_PATH}/rerun_reports/${stageName}_rerun_results.html")}"
            }
        }

        // Unguarded error() on purpose -- catchError here would swallow the
        // throw that cacheErrorAndUploadResult relies on to fail the build.
        // Keep rerun failures distinct from unexpected terminations and check
        // them before the timeout path.
        // A test failure whose deciding pytest output carries an infra signature is
        // rethrown as that InfraFailure, so the outer retry layer can retry it on a fresh node.
        def runTestsInfraFailure = null
        if (runTestsError != null &&
                runTestsExitCode in [RUN_TESTS_EXIT_TESTS_FAILED, RUN_TESTS_EXIT_TESTS_NOT_RERUN]) {
            def classified = classifyRunTestsFailure(
                pipeline, runTestsError, stageName, retryContext?.scope ?: InfraFailure.K8S)
            if (classified instanceof InfraFailure) {
                runTestsInfraFailure = classified
            }
        }
        if (runTestsInfraFailure != null) {
            throw runTestsInfraFailure
        }

        def unfinishedTests = false
        preservePrimaryFailure(runTestsError, agentLossWins) {
            unfinishedTests = generateTimeoutTestResultXml(pipeline, stageName)
        }
        if (runTestsExitCode in [RUN_TESTS_EXIT_TESTS_FAILED, RUN_TESTS_EXIT_TESTS_NOT_RERUN] &&
                refreshFailedTestWaives(llmSrc, stageName, [testDbList: testDBList], prefetchedReads)) {
            return
        }

        if (runTestsExitCode == RUN_TESTS_EXIT_TESTS_FAILED) {
            error "Some tests still failed after rerun attempts, please check the test report."
        }

        if (unfinishedTests || fileExists("${stageName}/results-timeout.xml")) {
            error "Some tests terminated unexpectedly, please check the test report."
        }

        if (runTestsExitCode == RUN_TESTS_EXIT_TESTS_NOT_RERUN) {
            error "Some tests failed and were not eligible for rerun under this stage's rerun policy (the rerun list log says why), please check the test report."
        }

        // Classify only the deciding failure evidence, not the step's echoed signature list.
        if (runTestsExitCode != 0) {
            throw classifyRunTestsFailure(
                pipeline, runTestsError, stageName, retryContext?.scope ?: InfraFailure.K8S)
        }
    }

}


// Single-attempt test path. The infra-failure retry loop now lives one layer up
// in `runKubernetesPodWithInfraRetry` so that retries get a fresh K8s pod
// (recovering from ImagePullBackOff, pod eviction, OOMKilled, JNLP disconnect,
// etc.). Callers that want pod-level retry pass through `postTag` (already
// composed with an attempt tag by the helper) and `isFinalAttempt` (so this
// function's `cacheErrorAndUploadResult` can suppress synthetic stage-fail XML
// and junit() for intermediate retryable failures).
def runLLMTestlistOnPlatform(pipeline, platform, testList, config=VANILLA_CONFIG, stageName="Undefined", splitId=1, splits=1, skipInstallWheel=false, postTag="", boolean isFinalAttempt=true, Map retryContext=null, boolean useClusterDurations=false, String prefetchedPackage="", Map prefetchedReads=null)
{
    cacheErrorAndUploadResult(pipeline, stageName, {
        // PMIx builds a singleton ID, singleton.{hostname}.{pid}, that must fit a
        // 50-byte buffer; our 63-character pod names overflow it and every
        // MpiPoolSession spawn fails. PMIX_HOSTNAME replaces only the name PMIx
        // sees, so the pod keeps its own for logging and for port sectioning in
        // getHostNodeName(). Kept out of runLLMTestlistOnPlatformImpl: the SLURM
        // path runs that on the compute node, where one shared name would break
        // locality. The ALLOW_RUN_AS_ROOT pair now comes from the image
        // (Dockerfile.multi); only the bare-metal sanity stages still set it.
        def testEnv = [
            "PMIX_HOSTNAME=mpi-node0",
        ]
        withEnv(testEnv) {
            runLLMTestlistOnPlatformImpl(pipeline, platform, testList, config, stageName, splitId, splits, skipInstallWheel, postTag, useClusterDurations, retryContext, prefetchedPackage, prefetchedReads)
        }
    }, {
        if (testFilter[(DEBUG_MODE)]) {
            try {
                timeout(time: 2, unit: 'HOURS') {
                    input message: "Pause 2 hours for Post-Debug. Please press the button to proceed when you finish debugging."
                }
            } catch (InterruptedException e) {
                echo "Post-debug session was interrupted by user or timeout"
                currentBuild.result = 'ABORTED'
                error("Pipeline aborted during post-debug session")
            } catch (Exception e) {
                echo "An error occurred during post-debug session: ${e.message}"
                currentBuild.result = 'FAILURE'
                error("Error in post-debug session: ${e.message}")
            }
        }
        // If the execution test list is null, remove the test result xml
        sh """
            ls -al ${stageName}/
            if ! grep -q '<testcase' ${stageName}/results.xml; then
                rm ${stageName}/results.xml || true
            fi
        """
        def llmPath = sh (script: "realpath .", returnStdout: true).trim()
        def llmSrc = "${llmPath}/${LLM_ROOT}${config}/TensorRT-LLM/src"
        // CPP tests will generate test result in ${llmSrc}/cpp/build_backup/, move these files to job result folder
        sh "ls -al ${llmSrc}/cpp/build_backup/ || true"
        sh "ls -al ${llmSrc}/cpp/build/ || true"
        // Sed for CPP test result
        sh "cd ${llmSrc}/cpp/build_backup/ && sed -i 's/\" classname=\"/\" classname=\"${stageName}./g' *.xml || true"
        sh "cd ${llmSrc}/cpp/build_backup/ && sed -i 's/testsuite name=\"[^\"]*\"/testsuite name=\"${stageName}\"/g' *.xml || true"
        // Sed for Pytest result
        sh "cd ${stageName} && sed -i 's/testsuite name=\"pytest\"/testsuite name=\"${stageName}\"/g' *.xml || true"
        // Copy CPP test result
        sh "cp ${llmSrc}/cpp/build_backup/*.xml ${stageName} || true"
        sh "ls -al ${stageName}/"
        if (platform?.toString()?.toLowerCase() != "cpu" && !stageName?.startsWith("CPU-")) {
            uploadPhaseTimeline(llmSrc, "${stageName}/phase_timeline.jsonl", stageName, "k8s", postTag)
        }
    }, false, postTag, isFinalAttempt, retryContext)
}


// Checks the wheel in wheelFile, a file on this node: check_pip_install.py installs it and runs the
// quickstart from it, and downloads no wheel.
def checkPipInstall(pipeline, String wheelFile)
{
    trtllm_utils.llmExecStepWithRetry(pipeline, script: """
        cd ${LLM_ROOT}/tests/unittest && \
        python3 check_pip_install.py --wheel_path '${wheelFile}'
        """)
}


// The Python tag of the wheel that the package sanity stage with this key builds. The key's
// first part names the Python version, as in "PY312-UB2404" and "PY312-DLFW".
def cpverFromSanityCheckKey(String key)
{
    def cpvers = [
        "PY312": "cp312",
        "PY314": "cp314",
    ]
    def pythonPart = key.tokenize('-')[0]
    if (!cpvers.containsKey(pythonPart)) {
        error "Unknown Python version '${pythonPart}' in package sanity stage key '${key}'"
    }
    return cpvers[pythonPart]
}


// The name of the CUDA package repository for the Ubuntu release that the package sanity stage
// with this key installs the wheel on. The key's second part names the release, as in
// "PY312-UB2404"; a key without an Ubuntu release, such as "PY312-DLFW", has no repository.
def cudaRepoFromSanityCheckKey(String key)
{
    def cudaRepos = [
        "UB2404": "ubuntu2404",
        "UB2604": "ubuntu2604",
    ]
    def ubuntuPart = key.tokenize('-')[1]
    if (!cudaRepos.containsKey(ubuntuPart)) {
        error "Unknown Ubuntu release '${ubuntuPart}' in package sanity stage key '${key}'"
    }
    return cudaRepos[ubuntuPart]
}


// Kitmaker reads each public-version wheel at its resolved artifact URL using its own identity.
def runKitmakerWheelDryRuns(pipeline, List<String> wheelUrls, publish_to)
{
    if (!wheelUrls) {
        return
    }
    def releaseScriptsDir = "release-scripts"
    def venv = ".venv-kitmaker"
    def python_bin = "${venv}/bin/python3"
    def dryRuns = []

    stage("Kitmaker Publish Dry Run") {
        catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
            if (!TRTLLM_RELEASE_REPO?.url || !TRTLLM_RELEASE_REPO?.commit) {
                error "TRTLLM_RELEASE_REPO is missing from globalVars; it is resolved by L0_MergeRequest"
            }
            if (!fileExists(python_bin)) {
                trtllm_utils.llmExecStepWithRetry(pipeline, script: """
                    set -e
                    python3 -m pip install 'virtualenv>=20.29.1,<22.0'
                    python3 -m virtualenv --system-site-packages '${venv}'
                """)
            }
            sh "rm -rf ${releaseScriptsDir}"
            trtllm_utils.checkoutSource(TRTLLM_RELEASE_REPO.url, TRTLLM_RELEASE_REPO.commit, releaseScriptsDir, false, true)
            trtllm_utils.llmExecStepWithRetry(
                pipeline,
                script: "${python_bin} -m pip install -r ${releaseScriptsDir}/requirements.txt")
            withCredentials([string(credentialsId: KITMAKER_CREDENTIALS_ID, variable: 'KITMAKER_API_TOKEN')]) {
                for (wheelUrl in wheelUrls) {
                    catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
                        retry(3) {
                            echo "Publishing Kitmaker wheel dry run for ${wheelUrl} with publish target ${publish_to}"
                            def resultData = sh(script: """${python_bin} ${releaseScriptsDir}/kitmaker_wheel.py publish \
                            --pic-email ${KITMAKER_DRY_RUN_PIC_EMAIL} \
                            --publish-to ${publish_to} \
                            --size large \
                            --wheel-urls ${wheelUrl} \
                            --no-upload
                        """, returnStdout: true).trim()
                            echo "${resultData}"
                            def resultJson = readJSON text: resultData
                            if (resultJson["release_uuid"]) {
                                dryRuns << [wheelUrl: wheelUrl, releaseUuid: resultJson["release_uuid"]]
                            }
                        }
                    }
                }
            }
        }
    }

    if (!dryRuns) {
        echo "Skipping Kitmaker wheel dry run check because publish did not return a release UUID"
        return
    }
    stage("Kitmaker Check Dry Run") {
        catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
            withCredentials([string(credentialsId: KITMAKER_CREDENTIALS_ID, variable: 'KITMAKER_API_TOKEN')]) {
                for (dryRun in dryRuns) {
                    catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE', catchInterruptions: false) {
                        retry(3) {
                            echo "Checking Kitmaker wheel dry run ${dryRun.releaseUuid} (${dryRun.wheelUrl})"
                            sh """${python_bin} ${releaseScriptsDir}/kitmaker_wheel.py check \
                                ${dryRun.releaseUuid} \
                                --wait \
                                --ignore-missing-logs-error
                            """
                        }
                    }
                }
            }
        }
    }
}


def publishedWheelName(pipeline, String directory, String suffix, String expectedVersion)
{
    def listing = fetchBuildArtifact(pipeline, directory, "", "list")
    def names = [] as Set
    for (line in listing.readLines()) {
        def name = line.trim()
        if (!(name ==~ /tensorrt_llm-[A-Za-z0-9_.+!\-]+\.whl/) || !name.endsWith(suffix)) {
            continue
        }
        def version = name.tokenize('-')[1]
        if (expectedVersion ? version == expectedVersion : !version.contains('+')) {
            names.add(name)
        }
    }
    if (names.size() != 1) {
        error("Expected one matching wheel in ${directory}, found ${names.toList()}.")
    }
    return names.iterator().next()
}


def checkPublishedWheelBolt(pipeline, String artifact, boolean boltConsume)
{
    if (!boltConsume) {
        return
    }
    def propertiesFile = "${pipeline.pwd(tmp: true)}/wheel-properties-${UUID.randomUUID()}.json"
    def status = fetchBuildArtifact(pipeline, artifact, propertiesFile, "properties")
    if (status != 0) {
        error("Fetching BOLT properties for ${artifact} failed with status ${status}.")
    }
    def props = readJSON(file: propertiesFile, returnPojo: true).properties
    if (!props?.get('bolt.applied')?.contains('true') ||
            (BOLT_PINNED_REF && !props.get('bolt.ref')?.contains(BOLT_PINNED_REF))) {
        error("Wheel ${artifact} does not carry the required BOLT metadata (bundle '${BOLT_PINNED_REF}').")
    }
}


def toStageName(gpuType, key)
{
    return "${gpuType}-PackageSanityCheck-${key}".toString()
}


def runPackageSanityTest(pipeline, key, values, String versionOverride, boolean boltConsume)
{
    def cpu_arch = values[1]
    def gpu_type = values[0].toLowerCase()
    if (values[0] == "B200_PCIe") {
        gpu_type = "b100-ts2"
    }
    if (values[0] == "RTX5090") {
        gpu_type = "rtx-5090"
    }

    def k8s_arch = "amd64"
    if (cpu_arch == AARCH64_TRIPLE) {
        k8s_arch = "arm64"
    }

    def isDlfw = values[2]
    def cpver = cpverFromSanityCheckKey(key)
    def expectedVersion = (versionOverride ?: "").trim()
    def slurmPlatform = values.size() > 6 ? values[6] : null
    def config = (cpu_arch == AARCH64_TRIPLE) ? LINUX_AARCH64_CONFIG : VANILLA_CONFIG
    def publicWheelDirectory = isDlfw ? "${cpu_arch}/dlfw" : cpu_arch
    def wheelDir = "${ARTIFACT_PATH}/${publicWheelDirectory}"
    def suffix = "-${cpver}-${cpver}-${values[5]}.whl"

    stage("[${toStageName(values[0], key)}] Run LLMAPI Test") {
        if (slurmPlatform) {
            def stageName = toStageName(values[0], key)
            def isDlfwImage = (values[3] == DLFW_IMAGE)
            def taskConfig = parseTaskConfigFromStageName(stageName)
            def slurmGpuCount = taskConfig ? taskConfig.system_gpu_count.toInteger() : 1
            runSanityTestOnSlurm(pipeline, [
                stageName: stageName,
                slurmPlatform: slurmPlatform,
                slurmGpuCount: slurmGpuCount,
                config: config,
                k8sArch: k8s_arch,
                containerImage: values[3],
                makoGpu: taskConfig ? taskConfig.gpu : values[0].tokenize('-')[0],
                postTag: "-SubJob-RunTest",
                sanityMode: "package",
                // Bare Ubuntu needs tzdata to replace /etc/localtime; DLFW already has Python.
                enrootExtraMounts: isDlfwImage ? [] : ["umount:/etc/localtime"],
                wheelSpec: [
                    wheelDir: wheelDir,
                    suffix: suffix,
                    expectedVersion: expectedVersion,
                    boltConsume: boltConsume,
                ],
                extraEnv: [
                    SANITY_IS_DLFW: isDlfwImage ? "true" : "",
                    SANITY_CUDA_REPO: !isDlfwImage ? cudaRepoFromSanityCheckKey(key) : "",
                    SANITY_CUDA_PLATFORM: (cpu_arch == X86_64_TRIPLE) ? "x86_64" : "sbsa",
                    SANITY_CUDA_TOOLKIT_PKG: SANITY_CUDA_TOOLKIT_PKG,
                    SANITY_EXTRA_TORCH_ARGS: values[4] ? SANITY_EXTRA_TORCH_ARGS : "",
                ],
            ])
            return
        }
        def pipInstallSanitySpec = createKubernetesPodConfig(values[3], gpu_type, k8s_arch)
        // The caller wraps this function in cacheErrorAndUploadResult, which reports this stage
        // from the parent agent. A second report here gives two entries for one failure.
        runKubernetesPodWithInfraRetry([reportAgentStartFailure: false], pipeline, pipInstallSanitySpec, "trt-llm", toStageName(values[0], key), { attemptTag, isFinalAttempt, retryContext = null ->
            echo "###### Prerequisites Start ######"
            echoNodeAndGpuInfo(pipeline, toStageName(values[0], key))
            // Clean up the pip constraint file from the base NGC PyTorch image.
            if (values[3] == DLFW_IMAGE) {
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "[ -f /etc/pip/constraint.txt ] && : > /etc/pip/constraint.txt || true")
                // Remove the python3-pygments pip package because the dlfw image already includes a Debian pygments package, which conflicts with the pip-installed version.
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "apt-get remove -y python3-pygments")
                // Remove stale nvidia-cutlass-dsl from the base image to prevent namespace
                // directory corruption when pip upgrades to the version required by tensorrt_llm.
                trtllm_utils.llmExecStepWithRetry(
                    pipeline,
                    script: "pip3 uninstall -y nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-base " +
                        "nvidia-cutlass-dsl-libs-core nvidia-cutlass-dsl-libs-cu12 " +
                        "nvidia-cutlass-dsl-libs-cu13 || true")
                trtllm_utils.llmExecStepWithRetry(pipeline, script: 'rm -rf $(python3 -c "import site; print(site.getsitepackages()[0])")/nvidia_cutlass_dsl*')
            }
            trtllm_utils.llmExecStepWithRetry(pipeline, script: "apt-get update && apt-get install -y python3-pip python3-dev git rsync curl wget")
            trtllm_utils.checkoutSource(LLM_REPO, env.gitlabCommit, LLM_ROOT, true, true)
            trtllm_utils.llmExecStepWithRetry(pipeline, script: "pip3 config set global.break-system-packages true")
            trtllm_utils.llmExecStepWithRetry(pipeline, script: "pip3 install 'requests>=2.32.4,<3'")
            trtllm_utils.llmExecStepWithRetry(pipeline, script: "pip3 uninstall -y tensorrt")
            if (values[3] != DLFW_IMAGE) {
                def ubuntu_version = cudaRepoFromSanityCheckKey(key)
                def platform = cpu_arch == X86_64_TRIPLE ? "x86_64" : "sbsa"
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "wget https://developer.download.nvidia.com/compute/cuda/repos/${ubuntu_version}/${platform}/cuda-keyring_1.1-1_all.deb -O cuda-keyring_1.1-1_all.deb")
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "dpkg -i cuda-keyring_1.1-1_all.deb")
                // Match the CUDA the DLFW base image builds the wheel with.
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "apt-get update && apt-get install -y ${SANITY_CUDA_TOOLKIT_PKG}")
            }
            // Install the public CUDA 13 PyTorch build in bare-metal environments
            if (values[4]) {
                echo "###### Extra CUDA 13 PyTorch install Start ######"
                // Must match what requirements.txt resolves to from the public index: the
                // wheel under test is linked against that libtorch, and a mismatch fails
                // the import with an undefined c10 symbol instead of a version error.
                // The internal mirror proxies https://download.pytorch.org/whl/cu132.
                trtllm_utils.llmExecStepWithRetry(pipeline, script: "pip3 install ${SANITY_EXTRA_TORCH_ARGS}")
            }

            // Read the wheel, the packaged build, and whatever else the sanity tests
            // read by name through the read helper before the wheel is installed, and
            // download trt-test-db, signed in to its index. Each helper removes
            // its netrc after each read, the tests take these files instead of
            // reading again, and their checkpoint watcher gets no netrc
            // (CHECKPOINT_NETRC_WITHHELD), so no Artifactory credential is in this
            // container once code from the wheel runs. The node's temporary directory
            // is outside the checkout and outside the workspace that the sanity tests
            // clear.
            def wheelName = publishedWheelName(pipeline, wheelDir, suffix, expectedVersion)
            def wheelArtifact = "${wheelDir}/${wheelName}"
            checkPublishedWheelBolt(pipeline, wheelArtifact, boltConsume)

            def readDir = "${pwd(tmp: true)}/llmapi-read-${UUID.randomUUID().toString()}"
            sh "mkdir -p '${readDir}/wheel' '${readDir}/package' '${readDir}/pip'"
            def wheelFile = "${readDir}/wheel/${wheelName}"
            // A wheel of about 2 GiB takes about 11 minutes at 3 MB/s.
            LocalTimeout.run(pipeline, 40, "wheel download") {
                fetchBuildArtifact(pipeline, wheelArtifact, wheelFile)
            }
            def packageName = BUILD_CONFIGS[config][TARNAME]
            def packageFile = "${readDir}/package/${packageName}"
            def packageArtifactPath = boltedTarArtifactPath(pipeline, config, packageName)
            LocalTimeout.run(pipeline, 30, "package download") {
                fetchBuildArtifact(pipeline, packageArtifactPath, packageFile)
            }
            def sanityPostTag = "-SubJob-RunTest" + attemptTag
            def sanityReads = prefetchTestlistReads(pipeline, toStageName(values[0], key), sanityPostTag, "${readDir}/reads")
            // The sanity tests take the trt-test-db that the packaged build names, so
            // the version is read from the package. tar fails for a package that lacks
            // ci_versions.properties, and for one that it cannot read, which the
            // extraction of the package fails on later. Either leaves the version to
            // the fallback of trtTestDbRequirement, whose log line says so. pip
            // downloads the package alone and installs nothing, so the image is still
            // as stock when checkPipInstall installs the wheel; renderTestDB installs
            // this copy later, without a sign-in.
            def packagedCiVersions = "${readDir}/ci_versions.properties"
            sh "tar --occurrence=1 -xzOf '${packageFile}' TensorRT-LLM/src/jenkins/ci_versions.properties > '${packagedCiVersions}' || rm -f '${packagedCiVersions}'"
            def testDbRequirement = trtTestDbRequirement(packagedCiVersions)
            def testDbDir = "${readDir}/pip"
            trtllm_utils.downloadFromTensorrtPypi(testDbRequirement, TENSORRT_PYPI_CREDENTIALS_ID, testDbDir)
            sanityReads[testDbRequirement] = [status: 0, file: testDbDir]

            // A stock image, so nothing here went through Dockerfile.multi or
            // install_base.sh: what a singleton MPI_Comm_spawn needs has to be
            // redone by hand, or checkPipInstall's quickstart hangs in
            // MpiPoolSession until the timeout. PRRTE will not fork its DVM as
            // root without these (Open MPI 4 only checked that in mpirun), and
            // PMIX_HOSTNAME is the hostname-too-long-for-MPI one -- see
            // runLLMTestlistOnPlatform.
            def libEnv = [
                "OMPI_ALLOW_RUN_AS_ROOT=1",
                "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1",
                "PRTE_ALLOW_RUN_AS_ROOT=1",
                "PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1",
                "PMIX_HOSTNAME=mpi-node0",
            ]
            echo "###### Check pip install Start ######"
            withEnv(libEnv) {
                // Retry 2 times if timeout occurs.
                sh "env | sort"
                trtllm_utils.llmRetry(1, "checkPipInstall", {
                    timeout(time: 30, unit: 'MINUTES') {
                        checkPipInstall(pipeline, wheelFile)
                    }
                })
            }
            echo "###### Run LLMAPI tests Start ######"

            // Resolve the real tensorrt_llm install location after pip install,
            // and expose UCX shared libraries shipped inside the wheel
            // (tensorrt_llm/libs/ucx/*.so and libtensorrt_llm_ucx_wrapper.so)
            // so dlopen can find them at test runtime.
            // Use `pip3 show` (metadata only) instead of `import tensorrt_llm`,
            // because importing executes tensorrt_llm/__init__.py which prints a
            // version banner to stdout and would pollute the captured path.
            def trtllmLibsDir = sh(
                script: "pip3 show tensorrt_llm | grep \"Location\" | awk -F\":\" '{ gsub(/ /, \"\", \$2); print \$2\"/tensorrt_llm/libs\"}'",
                returnStdout: true,
            ).replaceAll("\\s","")
            libEnv += ["LD_LIBRARY_PATH+trtllm_ucx=${trtllmLibsDir}/ucx"]
            libEnv += ["LD_LIBRARY_PATH+trtllm_libs=${trtllmLibsDir}"]

            // The sanity tests run code from the wheel, so their checkpoint watcher
            // uploads nothing. Their final archive goes through the Jenkins
            // Artifactory plugin, which keeps its credential in the agent process.
            CHECKPOINT_NETRC_WITHHELD << (toStageName(values[0], key) + sanityPostTag)
            withEnv(libEnv) {
                sh "env | sort"
                runLLMTestlistOnPlatform(pipeline, gpu_type, "l0_sanity_check", config, toStageName(values[0], key), 1, 1, true, sanityPostTag, isFinalAttempt, retryContext, false, packageFile, sanityReads)
            }
        })
    }
}


def runWheelRelease(pipeline, Map sanityCheckConfigs, String versionOverride, boolean kitmakerDryRun, boolean boltConsume)
{
    def expectedVersion = (versionOverride ?: "").trim()
    def kitmakerWheelUrls = []
    def failures = []

    for (key in sanityCheckConfigs.keySet().toList()) {
        def values = sanityCheckConfigs[key]
        def cpu_arch = values[1]
        def isDlfw = values[2]
        def needRepack = isDlfw && !expectedVersion.contains('+')
        def needKitmaker = kitmakerDryRun && !expectedVersion.contains('+')
        if (!needRepack && !needKitmaker) {
            continue
        }
        try {
            def cpver = cpverFromSanityCheckKey(key)
            def publicWheelDirectory = isDlfw ? "${cpu_arch}/dlfw" : cpu_arch
            def wheelDir = "${ARTIFACT_PATH}/${publicWheelDirectory}"
            def suffix = "-${cpver}-${cpver}-${values[5]}.whl"
            def wheelName = publishedWheelName(pipeline, wheelDir, suffix, expectedVersion)
            def wheelArtifact = "${wheelDir}/${wheelName}"
            checkPublishedWheelBolt(pipeline, wheelArtifact, boltConsume)

            if (needRepack) {
                def workDir = "${pwd(tmp: true)}/dlfw-repack-${UUID.randomUUID().toString()}"
                def downloadedWheel = "${workDir}/${wheelName}"
                def localWheelDir = "local-version"
                sh "mkdir -p '${workDir}' && rm -rf '${localWheelDir}'"
                try {
                    timeout(time: 40, unit: 'MINUTES') {
                        fetchBuildArtifact(pipeline, wheelArtifact, downloadedWheel)
                    }
                    trtllm_utils.checkoutFile(LLM_REPO, env.gitlabCommit, "jenkins/scripts/repack_wheel.py", "repack-scripts")
                    def ngcVersion = sh(returnStdout: true, script: 'echo "$NVIDIA_PYTORCH_VERSION"').trim()
                    if (!(ngcVersion ==~ /\d+\.\d+/)) {
                        error("Invalid NVIDIA_PYTORCH_VERSION in the DLFW build image: '${ngcVersion}'")
                    }
                    def localVersion = "ngcpytorch${ngcVersion.replace('.', '')}"
                    def localWheelPath = sh(returnStdout: true, script:
                        "python3 'repack-scripts/repack_wheel.py' '${downloadedWheel}' '${localVersion}' " +
                        "--output-dir '${localWheelDir}'").readLines().last().trim()
                    def localWheelName = localWheelPath.tokenize('/').last()
                    trtllm_utils.uploadArtifacts(
                        "${localWheelDir}/${localWheelName}",
                        trtllm_utils.llmArtifactsRepoPath("aws", "${UPLOAD_PATH}/${cpu_arch}/"),
                        "aws")
                } finally {
                    sh "rm -rf '${workDir}' '${localWheelDir}'"
                }
            }

            if (needKitmaker) {
                kitmakerWheelUrls << trtllm_utils.llmArtifactsUrl("aws", wheelArtifact)
            }
        } catch (InterruptedException e) {
            throw e
        } catch (Exception e) {
            echo "[wheel-release] ${key} failed: ${e}"
            failures << "${key}: ${e.getMessage() ?: e}"
        }
    }

    if (kitmakerWheelUrls) {
        runKitmakerWheelDryRuns(pipeline, kitmakerWheelUrls, KITMAKER_PUBLISH_TO)
    }
    if (failures) {
        error("Wheel release failed: ${failures.join('; ')}")
    }
}


def runImageBuildCheck(pipeline, cpu_arch)
{
    sh "pwd && ls -alh"
    sh "env | sort"
    sh "ccache -sv"

    trtllm_utils.checkoutSource(LLM_REPO, env.gitlabCommit, "tensorrt_llm", true, true)
    // Random sleep to avoid resource contention
    sleep(10 * Math.random())
    sh "curl ifconfig.me || true"
    sh "nproc && free -g && hostname"
    sh "cat ${CCACHE_DIR}/ccache.conf"
    sh "bash -c 'pip3 show tensorrt || true'"
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "#!/bin/bash \n" + "cd tensorrt_llm/ && pip3 install -r requirements-dev.txt")
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "#!/bin/bash \n" + "cd tensorrt_llm/ && pip3 install -r requirements-grpc-smg.txt")
    def buildArgs = "--clean --nixl_root /opt/nvidia/nvda_nixl"
    if (cpu_arch == AARCH64_TRIPLE) {
        buildArgs += " -a '90;100;103;107;120;121'"
    } else {
        buildArgs += " -a '80;86;89;90;100;103;107;120'"
    }

    withEnv([
        "TRTLLM_BUILD_SOURCE_COMMIT=${env.gitlabCommit}",
        "TRTLLM_VERSION_OVERRIDE=",
    ]) {
        trtllm_utils.llmExecStepWithRetry(pipeline, script: "#!/bin/bash \n" + "cd tensorrt_llm/ && python3 scripts/build_wheel.py --use_ccache -G Ninja -j ${BUILD_JOBS} -D 'WARNING_IS_ERROR=ON' --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON ${buildArgs}")
    }

    def wheelName = sh(returnStdout: true, script: 'cd tensorrt_llm/build && ls -1 *.whl').trim()

    def wheelPath = "${cpu_arch}/imageTest/${wheelName}"
    trtllm_utils.uploadArtifacts(
        "tensorrt_llm/build/${wheelName}",
        trtllm_utils.llmArtifactsRepoPath("aws", "${UPLOAD_PATH}/${cpu_arch}/imageTest/"),
        "aws")
    // Test preview installation
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "#!/bin/bash \n" + "cd tensorrt_llm/ && pip3 install pytest build/tensorrt_llm-*.whl")

    // Upload attribution files when they exist
    def attrDir = "tensorrt_llm/cpp/build/attribution"
    def wheelBase = wheelName.replace('.whl', '')
    for (f in ["missing_files.json", "import_payload.json", "file_mappings.json"]) {
        if (fileExists("${attrDir}/${f}")) {
            trtllm_utils.uploadArtifacts("${attrDir}/${f}",
                trtllm_utils.llmArtifactsRepoPath("aws", "${UPLOAD_PATH}/${cpu_arch}/attribution/imageTest/${wheelBase}/"), "aws")
        }
    }
    return wheelPath
}


def runPackageSanityCheck(pipeline, wheelArtifact, reinstall_dependencies=false)
{
    // Random sleep to avoid resource contention
    sleep(10 * Math.random())
    sh "curl ifconfig.me || true"
    sh "nproc && free -g && hostname"
    sh "bash -c 'pip3 show tensorrt || true'"
    sh "cat ${MODEL_CACHE_DIR}/README"
    sh "nvidia-smi && nvidia-smi -q && nvidia-smi topo -m"

    sh "pwd && ls -alh"
    fetchBuildArtifact(pipeline, wheelArtifact, wheelArtifact.tokenize('/').last())

    if (reinstall_dependencies) {
        // Test installation in the new environment
        // Preserve CUDA 13 torch and torchvision packages
        def pip_keep = "^pip==|^torch==|^torchvision=="
        sh "bash -c 'pip3 list --format=freeze | grep -Ev \"${pip_keep}\" | xargs -r pip3 uninstall -y'"
        sh "bash -c 'yum remove -y libcudnn* libnccl* libcublas* && rm -rf /usr/local/tensorrt'"
    }
    //WAR: remove python3-pygments first since it is installed in NGC PyTorch image
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "apt-get remove -y python3-pygments")

    // Test preview installation
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "bash -c 'pip3 install pytest tensorrt_llm-*.whl'")

    fetchBuildArtifact(pipeline, "${ARTIFACT_PATH}/${linuxPkgName}", linuxPkgName)
    sh "tar -zvxf ${linuxPkgName}"

    // TODO: The steps below drove the removed TensorRT engine flow (trtllm-build / examples/run.py).
    // When re-enabling this sanity check, use PyTorch backend test samples instead
    // (e.g. examples/llm-api/quickstart_example.py).
    // trtllm_utils.llmExecStepWithRetry(pipeline, script: "bash -c 'cd tensorrt_llm/examples/models/core/gpt && python3 ../../../generate_checkpoint_config.py --architecture GPTForCausalLM --dtype float16'")
    // trtllm_utils.llmExecStepWithRetry(pipeline, script: "bash -c 'cd tensorrt_llm/examples/models/core//gpt && trtllm-build --model_config config.json --log_level verbose'")
    // trtllm_utils.llmExecStepWithRetry(pipeline, script: "bash -c 'cd tensorrt_llm/examples/models/core/gpt && python3 ../../../run.py --max_output_len 4 --end_id -1'")
}

def checkStageNameSet(stageNames, jobKeys, paramName) {
    echo "Validate stage names for the passed GitLab bot params [${paramName}]."
    def unmatchedNames = stageNames.findAll { pattern ->
        if (pattern.contains('*')) {
            // Wildcard pattern: check that it matches at least one stage
            !jobKeys.any { key -> stageMatchesPattern(key, pattern) }
        } else {
            // Exact name: check that it exists
            !(pattern in jobKeys)
        }
    }
    if (unmatchedNames) {
        def sortedJobKeys = jobKeys.sort()
        throw new Exception("Cannot find the stage names [${unmatchedNames}] from the passed params [${paramName}]. Available stage names (${sortedJobKeys.size()} total):\n${sortedJobKeys.collect { "    ${it}" }.join('\n')}")
    }
}

def checkStageName(stageNames) {
    def invalidStageName = stageNames.findAll { !(it ==~ /[-\+\w\[\]]+/) }
    if (invalidStageName) {
        throw new Exception("Invalid stage name: [${invalidStageName}], we only support chars '-+_[]0-9a-zA-Z' .")
    }
}

def ensureStageResultNotUploaded(stageName) {
    if(!GlobalState.uploadResultStageNames.contains(stageName)) {
        GlobalState.uploadResultStageNames.add(stageName)
    } else {
        stage('Upload Test Result') {
            catchError(buildResult: 'FAILURE', stageResult: 'FAILURE') {
                error "Upload test results for ${stageName} failed because it has already been uploaded."
            }
        }
    }
}

// TODO: Update existing functions to use runInDockerOnNodeMultiStage and get rid of runInDockerOnNode
def runInDockerOnNodeMultiStage(image, label, dockerArgs, partitionTimeout, needToDeleteDir=true)
{
    return {
        runner -> node(label) {
            try {
                if (needToDeleteDir) {
                    deleteDir()
                }
                stage('Pull Docker Image') {
                    withCredentials([usernamePassword(
                        credentialsId: ARTIFACTORY_CREDENTIALS_ID,
                        usernameVariable: 'USERNAME',
                        passwordVariable: 'PASSWORD'
                    )]) {
                        sh """
                            set +x
                            echo "\$PASSWORD" | docker login ${ARTIFACTORY_DOCKER_HOST} -u "\$USERNAME" --password-stdin
                        """
                    }
                    docker.image(image).pull()
                }
                // We submit the Slurm job with the Slurm partition's time spec.
                // Minus 10 minutes to avoid the Slurm job being stopped earlier.
                timeout(time: partitionTimeout - 10, unit: 'MINUTES') {
                    docker.image(image).inside(dockerArgs) {
                        trtllm_utils.setupGithubFetchAuth()
                        runner()
                    }
                }
            } catch (Exception e) {
                if (e.getMessage()?.contains("Failed to kill container")) {
                    echo "Known benign error ignored: ${e.getMessage()}"
                } else {
                    throw e // Re-throw if it's a different Exception
                }
            }
        }
    }
}

def runInEnrootOnNode(label, partitionTimeout)
{
    return {
        runner -> node(label) {
            trtllm_utils.setupGithubFetchAuth()
            // We submit the Slurm job with the Slurm partition's time spec.
            // Minus 10 minutes to avoid the Slurm job being stopped earlier.
            timeout(time: partitionTimeout - 10, unit: 'MINUTES') {
                runner()
            }
        }
    }
}

def launchKubernetesStagePod(pipeline, podSpec, containerName, String stageName, Map opts = [:], Closure runner)
{
    def stagePodSpec
    try {
        stagePodSpec = ciNodePolicy.apply(podSpec, [pipeline: "L0_Test", stage: stageName])
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "[NODE-EXCLUSION] ${stageName}: failed to apply node policy: ${e.toString()}"
        if (opts.reportFailure != false) {
            // Report before launch from an isolated parent-agent directory; no test tracker exists yet.
            def resultStage = stageName.replaceAll(/[^-+\w\[\]]/, "_")
            def postTag = opts.postTag ?: ""
            preservePrimaryFailure(e) {
                try {
                    dir("node-policy-${resultStage}${postTag}") {
                        cacheErrorAndUploadResult(pipeline, resultStage, { throw e }, {}, true,
                            postTag, opts.isFinalAttempt != false, opts.retryContext, false, false)
                    }
                } catch (Exception reportError) {
                    if (!reportError.is(e)) throw reportError
                }
            }
        }
        throw e
    }
    trtllm_utils.launchKubernetesPodWithPlacement(pipeline, stagePodSpec, containerName, opts.placementContext, runner)
}

def runInKubernetes(pipeline, podSpec, containerName)
{
    return {
        stageName, runner -> stage(stageName) {
            launchKubernetesStagePod(pipeline, podSpec, containerName, stageName) {
                echoNodeAndGpuInfo(pipeline, stageName)
                runner()
            }
        }
    }
}

// Reports a stage with a final failure before its body starts. A final failure gets
// no retry. The cause is the node policy, the pod launch, or the set-up of the agent.
// The body did not run, thus the stage has no result. The function runs on the parent
// agent, in a directory of its own. The directory is outside the workspace, thus the
// workspace cleanup of a different stage does not remove it. The function makes the
// "Stage Failed" entry of the test report and uploads the entry with the tag of the attempt.
def uploadAgentStartFailureResult(pipeline, String stageName, String postTag, Throwable failure)
{
    def resultStage = stageName.replaceAll(/[^-+\w\[\]]/, "_")
    echo "[INFRA-RETRY] ${stageName}: the stage failed before its body started. The parent agent reports the stage failure."
    preservePrimaryFailure(failure) {
        try {
            dir("${pwd(tmp: true)}/agent-start-${resultStage}${postTag}") {
                // The call sets isFinalAttempt to true and gives no retry context. Thus
                // cacheErrorAndUploadResult does not suppress the entry.
                cacheErrorAndUploadResult(pipeline, resultStage, { throw failure }, {}, true,
                    postTag, true, null, false, false)
            }
        } catch (Exception reportError) {
            if (!reportError.is(failure)) throw reportError
        }
    }
}

// Retry-aware K8s pod launcher. Mirrors the SLURM retry loop's classification
// (classify(ex, InfraFailure.K8S)), budget (K8S_INFRA_RETRY_MAX), and backoff,
// but operates at the pod-launch level so transient pod failures
// (ImagePullBackOff, eviction, OOMKilled, JNLP disconnect, node NotReady) get
// a fresh pod on each retry rather than
// retrying the test body inside a dying pod.
//
// `runner` is invoked with `(attemptTag, isFinalAttempt, retryContext)`. Callers append
// `attemptTag` to any postTag they pass into cacheErrorAndUploadResult so each
// attempt's tar and ensureStageResultNotUploaded guard key are unique;
// `isFinalAttempt` lets cacheErrorAndUploadResult suppress synthetic stage-fail
// XML and junit() for intermediate retryable failures so the per-build test
// report isn't poisoned by transient infra blips that the next attempt
// recovers from.
//
// Options (Map; all optional):
//   singleAttempt (bool, default false) skip the retry loop entirely; run
//                                       once with attemptTag="" and
//                                       isFinalAttempt=true. Used by SLURM
//                                       dispatcher closures so the outer
//                                       pod-level retry does not nest on top
//                                       of the inner SLURM retry and inflate
//                                       the worst-case attempt budget.
//   reportAgentStartFailure (bool, default true) report a stage with a final
//                                       failure before its body starts. A
//                                       final failure gets no retry. The cause
//                                       is the node policy, the pod launch, or
//                                       the set-up of the agent. Set it to
//                                       false if the caller reports the stage
//                                       from the parent agent. The option has
//                                       no effect with singleAttempt or in
//                                       DEBUG_MODE.
def runKubernetesPodWithInfraRetry(Map opts = [:], pipeline, podSpec, containerName, String stageName, Closure runner)
{
    boolean singleAttempt = opts.singleAttempt ?: false
    boolean reportsAgentStartFailure = opts.reportAgentStartFailure != false
    // SLURM dispatcher pods opt in to off-pod resource reconciliation: on a
    // mid-run pod death their SLURM job / Jenkins node would otherwise leak.
    boolean slurmDispatcher = opts.slurmDispatcher ?: false
    // Per-stage override of the K8s pod-level infra-retry budget (opts.infraRetryMax,
    // 0 = no retry) so resource-scarce pools can cap or disable stage retries. Applies
    // to the outer test-pod retry loop below; the singleAttempt launch-retry keeps the
    // global (relaunching a dispatcher pod doesn't tax the scarce test hardware). SLURM
    // dispatchers carry the same opt through to their inner SLURM retry via retryContext.
    int k8sInfraRetryMax = resolveInfraRetryMax(InfraFailure.K8S, opts.infraRetryMax as Integer)

    // DEBUG_MODE preserves the existing 2-hour-input human-inspection workflow
    // inside runLLMTestlistOnPlatform's finallyRunner: a single attempt only.
    if (testFilter[(DEBUG_MODE)]) {
        launchKubernetesStagePod(pipeline, podSpec, containerName, stageName, { runner("", true, null) })
        return
    }

    // singleAttempt opts out of the outer pod-level *execution* retry: the inner
    // retry (e.g. SLURM) owns re-runs, and re-running after work has started
    // could double-submit. But a failure *before* the runner body begins is a
    // pod/agent launch failure (the JNLP agent never came online, the node was
    // pulled during provisioning, etc.): nothing has been dispatched yet, so
    // relaunching a fresh pod -- steered off the bad node by host-node avoidance
    // -- is safe and is the only way these recover. Retry launch failures only;
    // once the runner starts (runnerStarted), honor singleAttempt and rethrow.
    if (singleAttempt) {
        def avoidedKubernetesHostNodes = []
        def launchAttempt = 0
        while (true) {
            launchAttempt++
            Map attemptPlacementContext = [runnerStarted: false]
            // Declared above the try so the catch can reference it when reconciling
            // a dispatcher-pod death: Groovy block-scopes a try-local `def`, so a
            // declaration inside the try is not visible in the catch (it would
            // resolve as an undefined property and throw MissingPropertyException).
            def attemptPodSpec = null
            try {
                if (launchAttempt > 1 && !avoidedKubernetesHostNodes.isEmpty()) {
                    echo "[INFRA-RETRY] ${stageName}: relaunching pod (attempt ${launchAttempt}), avoiding prior host node(s): ${avoidedKubernetesHostNodes.join(', ')}"
                }
                attemptPodSpec = trtllm_utils.withKubernetesHostNodeExclusion(podSpec, avoidedKubernetesHostNodes)
                if (slurmDispatcher) {
                    // Record the dispatcher pod spec so the off-pod finalizer/sweep can
                    // launch a fresh cleanup pod if this pod dies mid-run.
                    registerSlurmResource(stageName, [podSpec: attemptPodSpec, containerName: containerName])
                }
                launchKubernetesStagePod(pipeline, attemptPodSpec, containerName, stageName,
                    [placementContext: attemptPlacementContext, postTag: "-node-policy-launch-${launchAttempt}",
                     isFinalAttempt: launchAttempt > K8S_INFRA_RETRY_MAX,
                     retryContext: [scope: InfraFailure.K8S, stageName: stageName, attempt: launchAttempt,
                         backoffMs: 60L * 1000L, infraRetryMax: K8S_INFRA_RETRY_MAX, launchOnly: true]], {
                    attemptPlacementContext.runnerStarted = true
                    runner("", true, null)
                })
                return
            } catch (Exception e) {
                def c = classifyFailure(pipeline, e, InfraFailure.K8S)
                if (c instanceof PipelineInterruption) throw e
                // Once the runner has started, this is an execution failure the
                // inner retry owns -- honor singleAttempt and do not re-run. But if
                // the dispatcher pod itself died mid-run, its in-pod cleanup could not
                // reach the login node, leaking the SLURM job / Jenkins node. We are
                // back on the parent context here, so reconcile them from a fresh
                // cleanup pod before failing closed.
                if (attemptPlacementContext.runnerStarted) {
                    if (slurmDispatcher && isDispatcherPodFailure(c)) {
                        // Pass this attempt's pod spec explicitly so the finalizer
                        // never depends on the registry entry's podSpec surviving a
                        // prior attempt's deregister.
                        finalizeOrphanedSlurmResource(pipeline, stageName, attemptPodSpec)
                    }
                    throw (c instanceof InfraFailure ? c : e)
                }
                if (!(c instanceof InfraFailure)) {
                    // UserFailure -> don't retry, but leave a trace: a pod/agent
                    // launch exception missing from PATTERN_CATALOG (e.g. a
                    // pod-scheduling timeout) lands here and would otherwise
                    // vanish with no log output at all.
                    echo "[INFRA-RETRY] ${stageName}: pod/agent launch failed before execution with no infra pattern matched (classified as user failure); not retrying. Exception: ${e.toString()}"
                    throw e
                }

                rememberAvoidedKubernetesHostNodes(avoidedKubernetesHostNodes, attemptPlacementContext.lastHostNode, stageName)

                if (launchAttempt > K8S_INFRA_RETRY_MAX) {
                    echo "[INFRA-RETRY] ${stageName}: pod launch failed before execution (${c.detectedPattern}), " +
                         "but max launch retries (${K8S_INFRA_RETRY_MAX}) exhausted after ${launchAttempt} attempts. Failing."
                    throw c
                }
                if (!hasBudgetForInfraRetry(pipeline, stageName, InfraFailure.K8S, c, launchAttempt, K8S_INFRA_RETRY_MAX, 60L * 1000L, true)) {
                    echo "[INFRA-RETRY] ${stageName}: pod launch failed (${c.detectedPattern}) is retryable, " +
                         "but remaining CI timeout budget is too small for a relaunch. Failing without retry."
                    throw c
                }

                echo "[INFRA-RETRY] ${stageName}: pod/agent launch failed before execution on attempt ${launchAttempt}: ${c.detectedPattern}"
                echo "[INFRA-RETRY] ${stageName}: Exception: ${e.toString()}"
                echo "[INFRA-RETRY] ${stageName}: Will relaunch (attempt ${launchAttempt + 1} of ${K8S_INFRA_RETRY_MAX + 1}) after 60s cooldown."
                sleep(60)
            }
        }
    }

    def attempt = 0
    // Severity of the previous attempt's classification, or null on first attempt.
    // Used to compute isFinalAttempt for the next attempt: a PERSISTENT prior
    // failure caps the budget at 1 retry (attempt 2 is final), so the next
    // attempt must not suppress synthetic stage-fail XML / junit().
    def lastSeverity = null
    def avoidedKubernetesHostNodes = []
    while (true) {
        attempt++
        // runnerStarted tells the catch block if the body of the stage started on an agent.
        Map attemptPlacementContext = [runnerStarted: false]
        // Attempt 1 keeps the caller-supplied postTag verbatim so the
        // canonical artifact name is unchanged for downstream consumers.
        // Retries append "-pod-N" to dodge the upload-once guard and
        // preserve every attempt's tarball in Artifactory. The "-pod-"
        // separator is distinct from the inner SLURM retry's "-attempt-"
        // suffix so the two nest unambiguously: outer-pod 2 / inner-attempt
        // 2 yields "-pod-2-attempt-2" rather than colliding with "-attempt-2".
        // The declaration is above the try because the catch block also reads it.
        def attemptTag = (attempt == 1) ? "" : "-pod-${attempt}"
        // Shared by result suppression and the retry decision for this attempt only.
        Map retryContext = [
            scope: InfraFailure.K8S,
            stageName: stageName,
            attempt: attempt,
            backoffMs: 60L * 1000L,
            infraRetryMax: opts.infraRetryMax,
            excludedKubernetesHostNodes: avoidedKubernetesHostNodes.collect(),
        ]
        try {
            if (attempt > 1) {
                echo "[INFRA-RETRY] ${stageName}: Starting attempt ${attempt} of ${k8sInfraRetryMax + 1}"
                if (!avoidedKubernetesHostNodes.isEmpty()) {
                    echo "[INFRA-RETRY] ${stageName}: avoiding prior Kubernetes host node(s): ${avoidedKubernetesHostNodes.join(', ')}"
                }
            }
            // For attempt 1 we don't yet know whether the failure (if any) will
            // be PERSISTENT, so use the worst-case multi-retry budget. From
            // attempt 2 onward we know the prior classification — if it was
            // PERSISTENT, effectiveMax for THIS attempt is 1, meaning attempt
            // 2 IS the final attempt; pass isFinalAttempt=true so the inner
            // cacheErrorAndUploadResult does not suppress synthetic stage-fail
            // XML / junit() on what would otherwise look (to it) like just
            // another intermediate attempt.
            def effectiveMaxThisAttempt = (lastSeverity == InfraFailure.PERSISTENT) ? Math.min(1, k8sInfraRetryMax) : k8sInfraRetryMax
            boolean isFinalAttempt = (attempt > effectiveMaxThisAttempt)
            def attemptPodSpec = trtllm_utils.withKubernetesHostNodeExclusion(podSpec, avoidedKubernetesHostNodes)
            // The catch block reports a final failure that occurs before the body of the stage starts.
            // The launch makes no report, thus a failure does not get two reports.
            launchKubernetesStagePod(pipeline, attemptPodSpec, containerName, stageName,
                [placementContext: attemptPlacementContext, reportFailure: false],
                {
                    attemptPlacementContext.runnerStarted = true
                    runner(attemptTag, isFinalAttempt, retryContext)
                })
            if (attempt > 1) {
                echo "[INFRA-RETRY] ${stageName}: Succeeded on attempt ${attempt}"
            }
            return
        } catch (Exception e) {
            // classifyFailure() handles FlowInterruptedException + exit-code-143 +
            // typed throws + originating-step evidence and cause-chain fallback, returning one of
            // PipelineInterruption / InfraFailure / UserFailure. Scope=K8S
            // ensures we only match catalog rows tagged K8S or BOTH; the new
            // scope-isolation guard inside classify() also prevents a typed
            // SLURM-scoped InfraFailure (e.g. from an inner SLURM retry that
            // exhausted its own budget) from being treated as K8s infra here.
            def c = classifyFailure(pipeline, e, InfraFailure.K8S, retryContext)
            if (c instanceof PipelineInterruption) throw e
            // The body of the stage uploads the results on its agent. A failure before the
            // body starts has no result, thus the parent agent reports a final failure.
            boolean needsAgentStartReport = reportsAgentStartFailure && !attemptPlacementContext.runnerStarted
            if (!(c instanceof InfraFailure)) {
                // UserFailure -> don't retry, but leave a trace so the decline
                // is diagnosable from the console (see the launch-loop twin above).
                echo "[INFRA-RETRY] ${stageName}: stage failed with no infra pattern matched (classified as user failure); not retrying. Exception: ${e.toString()}"
                // A user failure gets no retry, thus the failure is final.
                if (needsAgentStartReport) {
                    uploadAgentStartFailureResult(pipeline, stageName, attemptTag, e)
                }
                throw e
            }

            rememberAvoidedKubernetesHostNodes(avoidedKubernetesHostNodes, attemptPlacementContext.lastHostNode, stageName)

            def effectiveMax = (c.severity == InfraFailure.PERSISTENT) ? Math.min(1, k8sInfraRetryMax) : k8sInfraRetryMax

            if (attempt > effectiveMax) {
                echo "[INFRA-RETRY] ${stageName}: Infrastructure failure (${c.detectedPattern}) " +
                     "but max retries (${effectiveMax}) exhausted after ${attempt} attempts. Failing."
                if (needsAgentStartReport) {
                    uploadAgentStartFailureResult(pipeline, stageName, attemptTag, c)
                }
                throw c
            }
            if (!hasBudgetForInfraRetry(pipeline, stageName, InfraFailure.K8S, c, attempt, effectiveMax, 60L * 1000L, true)) {
                echo "[INFRA-RETRY] ${stageName}: Infrastructure failure (${c.detectedPattern}) is retryable, " +
                     "but remaining CI timeout budget is too small for another K8s attempt. Failing without retry."
                if (needsAgentStartReport) {
                    uploadAgentStartFailureResult(pipeline, stageName, attemptTag, c)
                }
                throw c
            }

            echo "[INFRA-RETRY] ${stageName}: Infrastructure failure detected on attempt ${attempt}: " +
                 "${c.detectedPattern}"
            echo "[INFRA-RETRY] ${stageName}: Exception: ${e.toString()}"
            echo "[INFRA-RETRY] ${stageName}: Will retry (attempt ${attempt + 1} of ${effectiveMax + 1}) after 60s cooldown."

            // Remember severity so the next attempt's isFinalAttempt is correct.
            lastSeverity = c.severity
            sleep(60)
        }
    }
}

// A {split} placeholder allows names such as Stage-{split}_of_8 without empty test shards.
def buildStageConfigs(stageName, platform, testlist, splitCount, gpuCount, nodeCount, runWithSbatch=false, useClusterDurations=false) {
    def configs = [:]
    for (int k = 1; k <= splitCount; k++) {
        def key = stageName.contains("{split}") ? stageName.replace("{split}", "${k}") : "${stageName}-${k}"
        configs[key] = [platform, testlist, k, splitCount, gpuCount, nodeCount, runWithSbatch, useClusterDurations]
    }
    return configs
}

// Deferrable-infra predicate for trtllm_utils.runBranchesWithInfraDefer. Every
// branch is checked under K8S -- where the motivating pod-scheduling abort
// (KubernetesClientTimeoutException) matches, and which also covers K8s-pod
// aborts of a SLURM dispatcher pod. A SLURM dispatcher stage (per stageScopes,
// built from opts.slurmDispatcher and Slurm-dispatched sanity configs) is
// ADDITIONALLY checked under SLURM so a
// SLURM-scoped abort (SSH outage to the head node, slurm_track ssh exit 255,
// monitor loss while the job is still active) defers too instead of cascading
// via failFast. The inner SLURM retry (runLLMTestlistOnSlurm) is already
// exhausted by the time the branch body returns, so this stays post-retry,
// mirroring the K8s path. Stages absent from stageScopes are K8S-only.
def infraDeferPredicate(def pipeline, Map stageScopes) {
    return { e, stageName ->
        boolean slurmScoped = (stageScopes[stageName] == InfraFailure.SLURM)
        classifyFailure(pipeline, e, InfraFailure.K8S) instanceof InfraFailure ||
            (slurmScoped && classifyFailure(pipeline, e, InfraFailure.SLURM) instanceof InfraFailure)
    }
}

def buildMultiNodeSBSAConfigs() {
    def multiNodesSBSAConfigs = [
        // Each GB200 testcase below uses 8 GPUs and 2 nodes.
        "GB200-8_GPUs-2_Nodes-PyTorch-1": ["auto:gb200-flex", "l0_gb200_multi_nodes", 1, 1, 8, 2],
        "GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-1": ["auto:gb200-flex", "l0_gb200_multi_nodes", 1, 3, 8, 2],
        "GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-2": ["auto:gb200-flex", "l0_gb200_multi_nodes", 2, 3, 8, 2],
        "GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-3": ["auto:gb200-flex", "l0_gb200_multi_nodes", 3, 3, 8, 2],
        // GB300 aggregated accuracy post-merge (4 GPUs per node).
        "GB300-8_GPUs-2_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-1": ["auto:gb300-flex", "l0_gb300_multi_nodes_node2_gpu8", 1, 3, 8, 2],
        "GB300-8_GPUs-2_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-2": ["auto:gb300-flex", "l0_gb300_multi_nodes_node2_gpu8", 2, 3, 8, 2],
        "GB300-8_GPUs-2_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-3": ["auto:gb300-flex", "l0_gb300_multi_nodes_node2_gpu8", 3, 3, 8, 2],
        "GB300-16_GPUs-4_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-1": ["auto:gb300-flex", "l0_gb300_multi_nodes_node4_gpu16", 1, 3, 16, 4],
        "GB300-16_GPUs-4_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-2": ["auto:gb300-flex", "l0_gb300_multi_nodes_node4_gpu16", 2, 3, 16, 4],
        "GB300-16_GPUs-4_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-3": ["auto:gb300-flex", "l0_gb300_multi_nodes_node4_gpu16", 3, 3, 16, 4],
    ]
    // PerfSanity post-merge stages: -k_of_N build slots as for the GB300 single-node stages above.
    // PerfSanity post-merge aggregated
    // 4 Nodes: Kimi K3 MXFP4 modeling_v2, TP16 attention on 16 GPUs in one NVLink domain
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB200-16_GPUs-4_Nodes-PyTorch-PerfSanity-Node4-GPU16-Post-Merge-{split}_of_2",
        "auto:gb200-flex",
        "l0_gb200_multi_nodes_perf_sanity_node4_gpu16",
        2,
        16,
        4
    )
    // GB300 PerfSanity post-merge disaggregated
    multiNodesSBSAConfigs += [
        // MiniMax-M3 150k1k con1 (gen modeling_v2 tp4): ctx1 (1 node, 2 GPUs) + gen1 tp4 (1 node, 4 GPUs) = 8 GPUs
        "GB300-8_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU2-GEN1-NODE1-GPU4-KeyModels-Post-Merge-2_of_2": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu2_gen1_node1_gpu4_key_models", 1, 1, 8, 2],
        // MiniMax-M3 150k1k con64 (gen modeling_v2 off): ctx1 (1 node, 2 GPUs) + gen1 tp4 (1 node, 4 GPUs) = 8 GPUs
        "GB300-8_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU2-GEN1-NODE1-GPU4-Post-Merge-3_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu2_gen1_node1_gpu4", 1, 1, 8, 2],
        // MiniMax-M3 150k1k con1 (gen modeling_v2 tp8): ctx1 (1 node, 2 GPUs) + gen1 tp8 (2 nodes, 8 GPUs) = 12 GPUs
        "GB300-12_GPUs-3_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU2-GEN1-NODE2-GPU8-KeyModels-Post-Merge-2_of_2": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu2_gen1_node2_gpu8_key_models", 1, 1, 12, 3],
        // MiniMax-M3 150k1k con128 (gen dep8): ctx1 (1 node, 2 GPUs) + gen1 dep8 (2 nodes, 8 GPUs) = 12 GPUs
        "GB300-12_GPUs-3_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU2-GEN1-NODE2-GPU8-Post-Merge-3_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu2_gen1_node2_gpu8", 1, 1, 12, 3],
        // Kimi-K3 160k1k con16: ctx16 (16 single-GPU DWDP ctx servers, 4 nodes) + gen1 helix8 (2 nodes, 8 GPUs) = 24 GPUs
        "GB300-24_GPUs-6_Nodes-PyTorch-Disagg-PerfSanity-CTX16-NODE4-GPU16-GEN1-NODE2-GPU8-Post-Merge-2_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx16_node4_gpu16_gen1_node2_gpu8", 1, 1, 24, 6],
        // Kimi-K3 160k1k con32: ctx16 (16 single-GPU DWDP ctx servers, 4 nodes) + gen1 helix16 (4 nodes, 16 GPUs) = 32 GPUs
        "GB300-32_GPUs-8_Nodes-PyTorch-Disagg-PerfSanity-CTX16-NODE4-GPU16-GEN1-NODE4-GPU16-Post-Merge-4_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx16_node4_gpu16_gen1_node4_gpu16", 1, 1, 32, 8],
        // 9 Nodes: ctx1 (1 node, 4 GPUs) + gen4 (2 nodes, 8 GPUs each) = 36 GPUs
        "GB300-36_GPUs-9_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU4-GEN4-NODE2-GPU8-Post-Merge-2_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen4_node2_gpu8", 1, 1, 36, 9],
        // 10 Nodes: ctx6 (1 node, 4 GPUs each) + gen1 (4 nodes, 16 GPUs) = 40 GPUs
        "GB300-40_GPUs-10_Nodes-PyTorch-Disagg-PerfSanity-CTX6-NODE1-GPU4-GEN1-NODE4-GPU16-Post-Merge-4_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx6_node1_gpu4_gen1_node4_gpu16", 1, 1, 40, 10],
        // 11 Nodes: ctx3 (1 node, 4 GPUs each) + gen1 (8 nodes, 32 GPUs) = 44 GPUs
        "GB300-44_GPUs-11_Nodes-PyTorch-Disagg-PerfSanity-CTX3-NODE1-GPU4-GEN1-NODE8-GPU32-Post-Merge-3_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx3_node1_gpu4_gen1_node8_gpu32", 1, 1, 44, 11],
        // 14 Nodes: ctx12 (1 node, 4 GPUs each) + gen1 (2 nodes, 8 GPUs) = 56 GPUs
        "GB300-56_GPUs-14_Nodes-PyTorch-Disagg-PerfSanity-CTX12-NODE1-GPU4-GEN1-NODE2-GPU8-Post-Merge-1_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx12_node1_gpu4_gen1_node2_gpu8", 1, 1, 56, 14],
    ]
    // gen_only_no_context: gen1 (2 nodes, 8 GPUs), no ctx fleet = 8 GPUs.
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-GEN1-NODE2-GPU8-Post-Merge-{split}_of_4",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes_perf_sanity_gen1_node2_gpu8",
        4,
        8,
        2
    )
    // gen_only_no_context: gen1 (4 nodes, 16 GPUs), no ctx fleet = 16 GPUs.
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB300-16_GPUs-4_Nodes-PyTorch-PerfSanity-GEN1-NODE4-GPU16-Post-Merge-{split}_of_4",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes_perf_sanity_gen1_node4_gpu16",
        2,
        16,
        4
    )
    multiNodesSBSAConfigs += [
        // gen_only_no_context: gen1 (2 nodes, 8 GPUs), no ctx fleet = 8 GPUs; key-model modeling_v2 case
        "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-GEN1-NODE2-GPU8-KeyModels-Post-Merge-2_of_2": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_gen1_node2_gpu8_key_models", 1, 1, 8, 2],
        // gen_only_no_context: gen1 (4 nodes, 16 GPUs), no ctx fleet = 16 GPUs; key-model modeling_v2 case
        "GB300-16_GPUs-4_Nodes-PyTorch-PerfSanity-GEN1-NODE4-GPU16-KeyModels-Post-Merge-2_of_2": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_gen1_node4_gpu16_key_models", 1, 1, 16, 4],
        // Kimi-K3 160k1k ctx_only: the DWDP16 ctx side as one 16-GPU attention-DP server on 4 nodes
        "GB300-16_GPUs-4_Nodes-PyTorch-PerfSanity-Node4-GPU16-Post-Merge-4_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_node4_gpu16", 1, 1, 16, 4],
        // gen_only_no_context: gen1 (8 nodes, 32 GPUs), no ctx fleet = 32 GPUs
        "GB300-32_GPUs-8_Nodes-PyTorch-PerfSanity-GEN1-NODE8-GPU32-Post-Merge-3_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_gen1_node8_gpu32", 1, 1, 32, 8],
    ]
    // Nemotron-Ultra-V3 8k64k con1 and GLM-5.3-Flash FP8 8k1k con16:
    // ctx1 (1 node, 4 GPUs) + gen1 (1 node, 4 GPUs) = 8 GPUs, one test per split.
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB300-8_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU4-GEN1-NODE1-GPU4-Post-Merge-{split}_of_4",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen1_node1_gpu4",
        2,
        8,
        2
    )
    // Mistral Large 4 NVFP4 8k1k con64/1024:
    // ctx1 (1 node, 4 GPUs) + gen1 (1 node, 4 GPUs) = 8 GPUs, one test per split.
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB300-8_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU4-GEN1-NODE1-GPU4-KeyModels-Post-Merge-{split}_of_2",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen1_node1_gpu4_key_models",
        2,
        8,
        2
    )
    // Mistral Large 4 NVFP4 modeling_v2 AgentX Pareto points (low/medium/high concurrency),
    // one per post-merge build slot (1, 4 and 3 of 4), so at most one runs per build.
    multiNodesSBSAConfigs += [
        // Low concurrency (con1): aggregated TP8 (2 nodes, 8 GPUs)
        "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-Node2-GPU8-AgentX-MistralLarge4-Post-Merge-1_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_node2_gpu8_mistral_large4_agentx", 1, 1, 8, 2],
        // Medium concurrency (con64): 1P2D DEP4 ctx (1 node, 4 GPUs) + 2x TP4 gen (2 nodes, 8 GPUs) = 12 GPUs
        "GB300-12_GPUs-3_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU4-GEN2-NODE1-GPU4-AgentX-MistralLarge4-Post-Merge-4_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen2_node1_gpu4_mistral_large4_agentx", 1, 1, 12, 3],
        // High concurrency (con360): 2P1D DEP4 ctx (2 nodes, 8 GPUs) + 1x DEP8 gen (2 nodes, 8 GPUs) = 16 GPUs
        "GB300-16_GPUs-4_Nodes-PyTorch-Disagg-PerfSanity-CTX2-NODE1-GPU4-GEN1-NODE2-GPU8-AgentX-MistralLarge4-Post-Merge-3_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx2_node1_gpu4_gen1_node2_gpu8_mistral_large4_agentx", 1, 1, 16, 4],
    ]
    // GB300 Kimi K3.1 Pro MXFP4 PerfSanity post-merge: aggregated (2-node TEP8, 4-node DEP16)
    // and disaggregated (standard 8k1k + AgentX Pareto points).
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-Node2-GPU8-Post-Merge-{split}_of_4",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes_perf_sanity_node2_gpu8",
        1,
        8,
        2
    )
    multiNodesSBSAConfigs += buildStageConfigs(
        "GB300-16_GPUs-4_Nodes-PyTorch-PerfSanity-Node4-GPU16-KimiK31-Post-Merge-{split}_of_4",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes_perf_sanity_node4_gpu16_kimi_k31",
        2,
        16,
        4
    )
    multiNodesSBSAConfigs += [
        // Kimi-K3.1 MXFP4 8k1k con128: ctx2 TEP8 (4 nodes, 16 GPUs) + gen1 DEP16 (4 nodes, 16 GPUs) = 32 GPUs
        "GB300-32_GPUs-8_Nodes-PyTorch-Disagg-PerfSanity-CTX2-NODE2-GPU8-GEN1-NODE4-GPU16-Post-Merge-1_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx2_node2_gpu8_gen1_node4_gpu16", 1, 1, 32, 8],
        // Kimi-K3.1 MXFP4 AgentX con56: ctx1 TEP8 (2 nodes, 8 GPUs) + gen3 TEP8 (6 nodes, 24 GPUs) = 32 GPUs
        "GB300-32_GPUs-8_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE2-GPU8-GEN3-NODE2-GPU8-Post-Merge-2_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node2_gpu8_gen3_node2_gpu8", 1, 1, 32, 8],
        // Kimi-K3.1 MXFP4 AgentX con1: ctx1 TEP8 (2 nodes, 8 GPUs) + gen1 TEP32 (8 nodes, 32 GPUs) = 40 GPUs
        "GB300-40_GPUs-10_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE2-GPU8-GEN1-NODE8-GPU32-Post-Merge-3_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node2_gpu8_gen1_node8_gpu32", 1, 1, 40, 10],
        // Kimi-K3.1 MXFP4 AgentX con540: ctx2 DEP16 (8 nodes, 32 GPUs) + gen1 DEP16 (4 nodes, 16 GPUs) = 48 GPUs
        "GB300-48_GPUs-12_Nodes-PyTorch-Disagg-PerfSanity-CTX2-NODE4-GPU16-GEN1-NODE4-GPU16-Post-Merge-4_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx2_node4_gpu16_gen1_node4_gpu16", 1, 1, 48, 12],
    ]
    // DeepSeek-V4.1-Flash NVFP4 AgentX Pareto points (low latency/middle/high throughput), gen on
    // modeling_v2, one per post-merge build slot (1, 2 and 4 of 4), so at most one runs per build.
    // Each DEP2 ctx server takes a whole node.
    multiNodesSBSAConfigs += [
        // Low latency (con84): 1x DEP2 ctx (1 node) + 4x TEP8 gen (2 nodes each) = 9 nodes, 36 GPUs
        "GB300-36_GPUs-9_Nodes-PyTorch-Disagg-PerfSanity-CTX1-NODE1-GPU2-GEN4-NODE2-GPU8-AgentX-DSV41Flash-Post-Merge-1_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx1_node1_gpu2_gen4_node2_gpu8_deepseek_v41_flash_agentx", 1, 1, 36, 9],
        // Middle (con7600): 7x DEP2 ctx (1 node each) + 1x DEP32 gen (8 nodes) = 15 nodes, 60 GPUs
        "GB300-60_GPUs-15_Nodes-PyTorch-Disagg-PerfSanity-CTX7-NODE1-GPU2-GEN1-NODE8-GPU32-AgentX-DSV41Flash-Post-Merge-2_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx7_node1_gpu2_gen1_node8_gpu32_deepseek_v41_flash_agentx", 1, 1, 60, 15],
        // High throughput (con7000): 5x DEP2 ctx (1 node each) + 1x DEP8 gen (2 nodes) = 7 nodes, 28 GPUs
        "GB300-28_GPUs-7_Nodes-PyTorch-Disagg-PerfSanity-CTX5-NODE1-GPU2-GEN1-NODE2-GPU8-AgentX-DSV41Flash-Post-Merge-4_of_4": ["auto:gb300-flex", "l0_gb300_multi_nodes_perf_sanity_ctx5_node1_gpu2_gen1_node2_gpu8_deepseek_v41_flash_agentx", 1, 1, 28, 7],
    ]
    return multiNodesSBSAConfigs
}

def launchTestJobs(pipeline, testFilter, globalVars)
{
    cbtsStageConfigs.clear()
    def versionOverride = globalVars[TRTLLM_VERSION_OVERRIDE] ?: ""
    def boltTriples = (globalVars[BOLT_CONSUME_TRIPLES] ?: "").toString()
        .split(",").collect { it.trim() }.findAll { it }
    def consumeSbsaBolt = globalVars[BOLT_CONSUME_BUILD]?.toString() == "true" &&
        (!boltTriples || AARCH64_TRIPLE in boltTriples)
    BOLT_PINNED_REF = globalVars[BOLT_PROFILE_REF]?.toString() ?: ""
    BOLT_TEST_BOLTED_TARBALL = consumeSbsaBolt && globalVars[BOLT_PUBLISH_VARIANT]?.toString() == "true"
    TRTLLM_RELEASE_REPO = globalVars["TRTLLM_RELEASE_REPO"]
    // IMPORTANT: Stage Configuration Syntax Requirement
    //
    // The test_to_stage_mapping.py script expects stage definitions in the following format:
    // "Stage-Name": ["platform", "yaml_file", splitId, split_count, gpu_count]
    //
    // Where:
    // - Stage-Name: Must be quoted string, used to identify the Jenkins stage
    // - platform: Hardware platform identifier (e.g., "a10", "h100-cr")
    // - yaml_file: Test database YAML filename without .yml extension (e.g., "l0_a10")
    // - splitId: Current split number (1-based)
    // - split_count: Total number of splits
    // - gpu_count: Number of GPUs required (optional, defaults to 1)
    //
    // This format is parsed by scripts/test_to_stage_mapping.py to provide bidirectional
    // mapping between test names and Jenkins stage names. Any changes to this syntax
    // may break the mapping functionality.

    x86TestConfigs = [
        "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 4],
        "CPU-Generic-x86-2": ["cpu", "l0_cpu", 2, 4],
        "CPU-Generic-x86-3": ["cpu", "l0_cpu", 3, 4],
        "CPU-Generic-x86-4": ["cpu", "l0_cpu", 4, 4],
        "DGX_H100-4_GPUs-CPP-1": ["dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
        "L40S-PyTorch-1": ["l40s", "l0_l40s", 1, 2],
        "L40S-PyTorch-2": ["l40s", "l0_l40s", 2, 2],
        // platform, test DB, split, splits, GPU count, ModelExpress sidecars
        // In this Kubernetes map only, an optional 6th element `true` attaches the Redis +
        // ModelExpress server sidecars and the CI ModelExpress env to the pod
        // (`createKubernetesPodConfig(..., values[5])`). The Slurm maps read slot 6 as the
        // node count and slot 7 as `runWithSbatch` instead. The Blackwell ModelExpress stage is in
        // the Slurm map below, where the services run as job steps.
        "DGX_H100-2_GPUs-PyTorch-ModelExpress-1": ["dgx-h100-x4", "l0_model_express", 1, 1, 2, true],
        "DGX_H100-4_GPUs-PyTorch-ModelExpress-OnDemand-1": ["dgx-h100-x4", "l0_model_express", 1, 1, 4, true],
        // The TP=4 rows: a TP=4 donor and a TP=4 receiver need eight GPUs, so they run on 8xH200.
        "DGX_H200-8_GPUs-PyTorch-ModelExpress-OnDemand-1": ["dgx-h200-x8", "l0_model_express", 1, 1, 8, true],
        // Post-merge only: the `stage: post_merge` rows of l0_model_express, i.e. the TP=1 smoke
        // rows of the non-representative families and the accuracy canaries.
        "DGX_H100-2_GPUs-PyTorch-ModelExpress-Post-Merge-1": ["dgx-h100-x4", "l0_model_express", 1, 1, 2, true],
        "RTX5090-CPP-1": ["rtx-5090", "l0_gb202", 1, 1],
        "RTX5080-PyTorch-1": ["rtx-5080", "l0_gb203", 1, 2],
        "RTX5080-PyTorch-2": ["rtx-5080", "l0_gb203", 2, 2],
        // Currently post-merge test stages only run tests with "stage: post_merge" mako
        // in the test-db. This behavior may change in the future.
        "L40S-PyTorch-Post-Merge-1": ["l40s", "l0_l40s", 1, 1],
        "L40S-FMHA-Post-Merge-1": ["l40s", "l0_l40s", 1, 1],
        "DGX_H200-8_GPUs-PyTorch-Post-Merge-1": ["dgx-h200-x8", "l0_dgx_h200", 1, 1, 8],
        "DGX_H200-4_GPUs-PyTorch-Post-Merge-1": ["dgx-h200-x4", "l0_dgx_h200", 1, 1, 4],
        // Disable RTXPro6000 stages due to nodes will be offline temporarily.
        // [TODO] Split tests between RTXPro6000 and RTXPro6000D and move reasonable mount of tests to pre-merge.
        // "RTXPro6000-PyTorch-Post-Merge-1": ["rtx-pro-6000", "l0_rtx_pro_6000", 1, 1],
        // "RTXPro6000-4_GPUs-PyTorch-Post-Merge-1": ["rtx-pro-6000-x4", "l0_rtx_pro_6000", 1, 2, 4],
        // "RTXPro6000-4_GPUs-PyTorch-Post-Merge-2": ["rtx-pro-6000-x4", "l0_rtx_pro_6000", 2, 2, 4],
        "RTXPro6000D-PyTorch-1": ["rtx-pro-6000d", "l0_rtx_pro_6000", 1, 1],
        "RTXPro6000D-PyTorch-Post-Merge-1": ["rtx-pro-6000d", "l0_rtx_pro_6000", 1, 1],
        // Disable RTXPro6000D-4_GPUs-PyTorch-Post-Merge-1 and RTXPro6000D-4_GPUs-PyTorch-Post-Merge-2 due to some nodes are offline temporarily.
        // "RTXPro6000D-4_GPUs-PyTorch-Post-Merge-1": ["rtx-pro-6000d-x4", "l0_rtx_pro_6000", 1, 2, 4],
        // "RTXPro6000D-4_GPUs-PyTorch-Post-Merge-2": ["rtx-pro-6000d-x4", "l0_rtx_pro_6000", 2, 2, 4],
    ]

    fullSet = x86TestConfigs.keySet() as Set
    x86TestConfigs = cbtsResizeSplits(x86TestConfigs)
    parallelJobs = x86TestConfigs.collectEntries{key, values -> [key, [createKubernetesPodConfig(LLM_DOCKER_IMAGE, values[0], "amd64", values[4] ?: 1, values.size() > 5 ? values[5] : false), { attemptTag, isFinalAttempt, retryContext = null ->
        def config = VANILLA_CONFIG
        if (key.contains("single-device")) {
            config = SINGLE_DEVICE_CONFIG
        }
        if (key.contains("llvm")) {
            config = LLVM_CONFIG
        }
        runLLMTestlistOnPlatform(pipeline, values[0], values[1], config, key, values[2], values[3], false, attemptTag, isFinalAttempt, retryContext)
    }]]}

    x86SlurmTestConfigs = [
        "DGX_H100-CPP-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],
        "DGX_H100-PyTorch-Ray-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],
        "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 6],
        "DGX_H100-PyTorch-2": ["auto:dgx-h100-x1", "l0_h100", 2, 6],
        "DGX_H100-PyTorch-3": ["auto:dgx-h100-x1", "l0_h100", 3, 6],
        "DGX_H100-PyTorch-4": ["auto:dgx-h100-x1", "l0_h100", 4, 6],
        "DGX_H100-PyTorch-5": ["auto:dgx-h100-x1", "l0_h100", 5, 6],
        "DGX_H100-PyTorch-6": ["auto:dgx-h100-x1", "l0_h100", 6, 6],
        "DGX_H100-PyTorch-Post-Merge-1": ["auto:dgx-h100-x1", "l0_h100", 1, 2],
        "DGX_H100-PyTorch-Post-Merge-2": ["auto:dgx-h100-x1", "l0_h100", 2, 2],
        "DGX_H100-FMHA-Post-Merge-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],
        "DGX_A100-CPP-1": ["auto:dgx-a100-x1", "l0_a100", 1, 1, 1, 1, true],
        "DGX_A100-PyTorch-1": ["auto:dgx-a100-x1", "l0_a100", 1, 6, 1, 1, true],
        "DGX_A100-PyTorch-2": ["auto:dgx-a100-x1", "l0_a100", 2, 6, 1, 1, true],
        "DGX_A100-PyTorch-3": ["auto:dgx-a100-x1", "l0_a100", 3, 6, 1, 1, true],
        "DGX_A100-PyTorch-4": ["auto:dgx-a100-x1", "l0_a100", 4, 6, 1, 1, true],
        "DGX_A100-PyTorch-5": ["auto:dgx-a100-x1", "l0_a100", 5, 6, 1, 1, true],
        "DGX_A100-PyTorch-6": ["auto:dgx-a100-x1", "l0_a100", 6, 6, 1, 1, true],
        "DGX_A100-PyTorch-Post-Merge-1": ["auto:dgx-a100-x1", "l0_a100", 1, 2, 1, 1, true],
        "DGX_A100-PyTorch-Post-Merge-2": ["auto:dgx-a100-x1", "l0_a100", 2, 2, 1, 1, true],
        "DGX_A100-CPP-Post-Merge-1": ["auto:dgx-a100-x1", "l0_a100", 1, 1, 1, 1, true],
        "DGX_A100-FMHA-Post-Merge-1": ["auto:dgx-a100-x1", "l0_a100", 1, 1, 1, 1, true],
        "DGX_H100-2_GPUs-PyTorch-Others-1": ["auto:dgx-h100-x2", "l0_dgx_h100", 1, 2, 2],
        "DGX_H100-2_GPUs-PyTorch-Others-2": ["auto:dgx-h100-x2", "l0_dgx_h100", 2, 2, 2],
        "DGX_H100-2_GPUs-PyTorch-Ray-1": ["auto:dgx-h100-x2", "l0_dgx_h100", 1, 1, 2],
        "DGX_H100-4_GPUs-PyTorch-DeepSeek-1": ["auto:dgx-h100-x4", "l0_dgx_h100", 1, 2, 4],
        "DGX_H100-4_GPUs-PyTorch-DeepSeek-2": ["auto:dgx-h100-x4", "l0_dgx_h100", 2, 2, 4],
        "DGX_H100-4_GPUs-PyTorch-Others-1": ["auto:dgx-h100-x4", "l0_dgx_h100", 1, 2, 4],
        "DGX_H100-4_GPUs-PyTorch-Others-2": ["auto:dgx-h100-x4", "l0_dgx_h100", 2, 2, 4],
        "DGX_H100-4_GPUs-PyTorch-Ray-1": ["auto:dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
        "DGX_H100-4_GPUs-PyTorch-Post-Merge-1": ["auto:dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
        "DGX_H100-4_GPUs-PyTorch-Ray-Post-Merge-1": ["auto:dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
        "DGX_B200-CPP-1": ["auto:dgx-b200-flex", "l0_b200", 1, 1, 1, 1, true],
        "DGX_B200-PyTorch-1": ["auto:dgx-b200-flex", "l0_b200", 1, 9, 1, 1, true],
        "DGX_B200-PyTorch-2": ["auto:dgx-b200-flex", "l0_b200", 2, 9, 1, 1, true],
        "DGX_B200-PyTorch-3": ["auto:dgx-b200-flex", "l0_b200", 3, 9, 1, 1, true],
        "DGX_B200-PyTorch-4": ["auto:dgx-b200-flex", "l0_b200", 4, 9, 1, 1, true],
        "DGX_B200-PyTorch-5": ["auto:dgx-b200-flex", "l0_b200", 5, 9, 1, 1, true],
        "DGX_B200-PyTorch-6": ["auto:dgx-b200-flex", "l0_b200", 6, 9, 1, 1, true],
        "DGX_B200-PyTorch-7": ["auto:dgx-b200-flex", "l0_b200", 7, 9, 1, 1, true],
        "DGX_B200-PyTorch-8": ["auto:dgx-b200-flex", "l0_b200", 8, 9, 1, 1, true],
        "DGX_B200-PyTorch-9": ["auto:dgx-b200-flex", "l0_b200", 9, 9, 1, 1, true],
        "DGX_B200-PyTorch-Post-Merge-1": ["auto:dgx-b200-flex", "l0_b200", 1, 4, 1, 1, true],
        "DGX_B200-PyTorch-Post-Merge-2": ["auto:dgx-b200-flex", "l0_b200", 2, 4, 1, 1, true],
        "DGX_B200-PyTorch-Post-Merge-3": ["auto:dgx-b200-flex", "l0_b200", 3, 4, 1, 1, true],
        "DGX_B200-PyTorch-Post-Merge-4": ["auto:dgx-b200-flex", "l0_b200", 4, 4, 1, 1, true],
        "DGX_B200-2_GPUs-PyTorch-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 2, 2, 1, true],
        "DGX_B200-2_GPUs-PyTorch-2": ["auto:dgx-b200-flex", "l0_dgx_b200", 2, 2, 2, 1, true],
        // ModelExpress on Blackwell: Redis and the ModelExpress server run as extra steps of the
        // Slurm job (see jenkins/scripts/slurm_model_express_services.sh); no Kubernetes sidecars.
        "DGX_B200-2_GPUs-PyTorch-ModelExpress-OnDemand-1": ["auto:dgx-b200-flex", "l0_model_express", 1, 1, 2, 1, true],
        "DGX_B200-4_GPUs-PyTorch-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-2": ["auto:dgx-b200-flex", "l0_dgx_b200", 2, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-3": ["auto:dgx-b200-flex", "l0_dgx_b200", 3, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-4": ["auto:dgx-b200-flex", "l0_dgx_b200", 4, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-Ray-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 1, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-Post-Merge-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-Post-Merge-2": ["auto:dgx-b200-flex", "l0_dgx_b200", 2, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-Post-Merge-3": ["auto:dgx-b200-flex", "l0_dgx_b200", 3, 4, 4, 1, true],
        "DGX_B200-4_GPUs-PyTorch-Post-Merge-4": ["auto:dgx-b200-flex", "l0_dgx_b200", 4, 4, 4, 1, true],
        "DGX_B200-8_GPUs-PyTorch-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 2, 8, 1, true],
        "DGX_B200-8_GPUs-PyTorch-2": ["auto:dgx-b200-flex", "l0_dgx_b200", 2, 2, 8, 1, true],
        "DGX_B200-8_GPUs-PyTorch-Post-Merge-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 1, 8, 1, true],
        // M3 CTX TP2/EP2 -> GEN TP4/EP1 C++ NIXL bounce accuracy (6 GPUs).
        "DGX_B200-6_GPUs-PyTorch-M3-Post-Merge-1": ["auto:dgx-b200-flex", "l0_dgx_b200_m3_6gpu", 1, 1, 6, 1, true],
        "DGX_B300-PyTorch-1": ["auto:dgx-b300-flex", "l0_b300", 1, 4, 1, 1, true],
        "DGX_B300-PyTorch-2": ["auto:dgx-b300-flex", "l0_b300", 2, 4, 1, 1, true],
        "DGX_B300-PyTorch-3": ["auto:dgx-b300-flex", "l0_b300", 3, 4, 1, 1, true],
        "DGX_B300-PyTorch-4": ["auto:dgx-b300-flex", "l0_b300", 4, 4, 1, 1, true],
        "DGX_B300-PyTorch-Post-Merge-1": ["auto:dgx-b300-flex", "l0_b300", 1, 2, 1, 1, true],
        "DGX_B300-PyTorch-Post-Merge-2": ["auto:dgx-b300-flex", "l0_b300", 2, 2, 1, 1, true],
        "DGX_B300-4_GPUs-PyTorch-1": ["auto:dgx-b300-flex", "l0_dgx_b300", 1, 1, 4, 1, true],
        // Keep this functional stage on AWS-PDX for EFA coverage.
        "DGX_B300-2_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-FUNCTIONAL-ONLY-1": ["b300-flex-aws-pdx", "l0_dgx_b300_efa_multi_nodes", 1, 1, 2, 2, true],
        "DGX_B300-4_GPUs-PyTorch-Post-Merge-1": ["auto:dgx-b300-flex", "l0_dgx_b300", 1, 2, 4, 1, true],
        "DGX_B300-4_GPUs-PyTorch-Post-Merge-2": ["auto:dgx-b300-flex", "l0_dgx_b300", 2, 2, 4, 1, true],
        "DGX_B300-8_GPUs-CPP-Post-Merge-1": ["auto:dgx-b300-flex", "l0_dgx_b300", 1, 1, 8, 1, true],
        // VisualGen PerfSanity post-merge test.
        // See the "-k_of_N" scheduling rules above the GB300 PerfSanity stage definitions.
        "DGX_B200-8_GPUs-PyTorch-VisualGen-PerfSanity-Post-Merge-4_of_4": ["auto:dgx-b200-flex", "l0_b200_visual_gen_perf_sanity", 1, 1, 8, 1, true],
        // Single-GPU Gemma4 PerfSanity post-merge baseline
        "DGX_B200-PyTorch-PerfSanity-Post-Merge-1_of_4": ["auto:dgx-b200-flex", "l0_b200_perf_sanity", 1, 1, 1, 1, true],
        // PerfSanity post-merge tests
        "DGX_B200-8_GPUs-PyTorch-PerfSanity-Post-Merge-2_of_4": ["auto:dgx-b200-flex", "l0_b200_multi_gpus_perf_sanity", 1, 1, 8, 1, true],
        "GR100-PyTorch-Post-Merge-1": ["auto:gr100-x1", "l0_gr100", 1, 2],
        "GR100-PyTorch-Post-Merge-2": ["auto:gr100-x1", "l0_gr100", 2, 2],
        // Single-GPU Rubin PerfSanity post-merge test: a Rubin copy of the B200 Qwen3.8-Flash-Next case, on the same builds
        "GR100-PyTorch-PerfSanity-Post-Merge-1_of_4": ["auto:gr100-x1", "l0_gr100_perf_sanity", 1, 1],
    ]
    fullSet += x86SlurmTestConfigs.keySet()
    x86SlurmTestConfigs = cbtsResizeSplits(x86SlurmTestConfigs)

    parallelSlurmJobs = x86SlurmTestConfigs.collectEntries{key, values -> [key, [createKubernetesPodConfig(X86_64_DOCKER_IMAGE, "slurm", "amd64"), { attemptTag, isFinalAttempt, retryContext = null ->
        // attemptTag comes from runKubernetesPodWithInfraRetry for the outer
        // dispatcher pod (when retry is enabled — see opts below) and is
        // threaded into runLLMTestlistOnSlurm so a future re-enable of outer
        // pod retry composes a unique postTag instead of colliding with the
        // dead pod's recorded upload. With singleAttempt:true (default for
        // SLURM stages) the outer retry is off and attemptTag is always "".
        def config = VANILLA_CONFIG
        if (key.contains("single-device")) {
            config = SINGLE_DEVICE_CONFIG
        }
        if (key.contains("llvm")) {
            config = LLVM_CONFIG
        }
        runLLMTestlistOnSlurm(pipeline, values[0], values[1], config, key, values[2], values[3], values[4] ?: 1, values[5] ?: 1, values[6] ?: false, false, attemptTag, false, retryContext?.infraRetryMax)
    }, [singleAttempt: true, slurmDispatcher: true]]]}
    // SLURM dispatcher pods run their own inner retry loop
    // (runLLMTestlistOnSlurm with SLURM_INFRA_RETRY_MAX). Disabling the outer
    // K8s pod retry (singleAttempt:true) here caps total attempts at
    // SLURM_INFRA_RETRY_MAX+1 instead of (SLURM_INFRA_RETRY_MAX+1) *
    // (K8S_INFRA_RETRY_MAX+1). Each SLURM attempt that hits the partition
    // walltime burns ~4h, so nesting the two layers cost up to ~36h per stage
    // on consistently-timing-out tests before this cap.

    parallelJobs += parallelSlurmJobs

    // SBSA machines from the Blossom machine pool
    SBSATestConfigs = [
        "CPU-Generic-arm-1": ["cpu", "l0_cpu", 1, 4],
        "CPU-Generic-arm-2": ["cpu", "l0_cpu", 2, 4],
        "CPU-Generic-arm-3": ["cpu", "l0_cpu", 3, 4],
        "CPU-Generic-arm-4": ["cpu", "l0_cpu", 4, 4],
        // DGX Spark is also named as GB10 Grace Blackwell Superchip.
        "GB10-PyTorch-1": ["gb10x", "l0_gb10", 1, 1],
    ]
    fullSet += SBSATestConfigs.keySet()
    SBSATestConfigs = cbtsResizeSplits(SBSATestConfigs)

    SBSASlurmTestConfigs = [
        // [platform, testList, splitId, splits, gpuCount, nodeCount?, runWithSbatch?, useClusterDurations?]
        // useClusterDurations=true: record actual test times so each cluster builds its own
        // .test_durations_<clusterName> baseline for load-balanced sharding.
        "GB200-4_GPUs-PyTorch-1": ["auto:gb200-x4", "l0_gb200_multi_gpus", 1, 6, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-2": ["auto:gb200-x4", "l0_gb200_multi_gpus", 2, 6, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-3": ["auto:gb200-x4", "l0_gb200_multi_gpus", 3, 6, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-4": ["auto:gb200-x4", "l0_gb200_multi_gpus", 4, 6, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-5": ["auto:gb200-x4", "l0_gb200_multi_gpus", 5, 6, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-6": ["auto:gb200-x4", "l0_gb200_multi_gpus", 6, 6, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-Post-Merge-1": ["auto:gb200-x4", "l0_gb200_multi_gpus", 1, 2, 4, 1, false, true],
        "GB200-4_GPUs-PyTorch-Post-Merge-2": ["auto:gb200-x4", "l0_gb200_multi_gpus", 2, 2, 4, 1, false, true],
        "GB10-PyTorch-Post-Merge-1": ["gb10x-single", "l0_gb10", 1, 1],
        "GB300-4_GPUs-PyTorch-1": ["auto:gb300-x4", "l0_gb300", 1, 6, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-2": ["auto:gb300-x4", "l0_gb300", 2, 6, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-3": ["auto:gb300-x4", "l0_gb300", 3, 6, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-4": ["auto:gb300-x4", "l0_gb300", 4, 6, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-5": ["auto:gb300-x4", "l0_gb300", 5, 6, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-6": ["auto:gb300-x4", "l0_gb300", 6, 6, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-1": ["auto:gb300-x4", "l0_gb300_multi_gpus", 1, 7, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-2": ["auto:gb300-x4", "l0_gb300_multi_gpus", 2, 7, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-3": ["auto:gb300-x4", "l0_gb300_multi_gpus", 3, 7, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-4": ["auto:gb300-x4", "l0_gb300_multi_gpus", 4, 7, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-5": ["auto:gb300-x4", "l0_gb300_multi_gpus", 5, 7, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-6": ["auto:gb300-x4", "l0_gb300_multi_gpus", 6, 7, 4, 1, true, false],
        "GB300-4_GPUs-PyTorch-Post-Merge-7": ["auto:gb300-x4", "l0_gb300_multi_gpus", 7, 7, 4, 1, true, false],
        "VR200-PyTorch-Post-Merge-1": ["auto:vr200-x1", "l0_vr200", 1, 1],
    ]
    // PerfSanity post-merge stages end in -k_of_N and run on the official post-merge builds whose
    // BUILD_NUMBER % N == k % N: key models (DeepSeek-V4.1-Flash, Mistral Large 4, and the
    // modeling_v2 cases of Kimi-K3, MiniMax-M3, and GLM-5.3-Flash) every 2 builds, the other cases (including the
    // modeling V1 cases of MiniMax-M3, Kimi-K3, and GLM-5.3-Flash) every 4. buildStageConfigs gives
    // split k slot k, so a list whose split count is not a multiple of N runs more splits on some
    // builds. A stage with a single split names its slot, chosen to offset this and keep each GPU
    // pool's load per build about even.
    SBSASlurmTestConfigs += buildStageConfigs(
        "GB300-4_GPUs-PyTorch-PerfSanity-KeyModels-Post-Merge-{split}_of_2",
        "auto:gb300-x4",
        "l0_gb300_multi_gpus_perf_sanity_key_models",
        2,
        4,
        1, true
    )
    SBSASlurmTestConfigs += buildStageConfigs(
        "GB300-4_GPUs-PyTorch-PerfSanity-Post-Merge-{split}_of_4",
        "auto:gb300-x4",
        "l0_gb300_multi_gpus_perf_sanity",
        4,
        4,
        1, true
    )
    // Cold-start warmup time of the key-model cases (test_warmup): each case every 4 builds,
    // one split per build.
    SBSASlurmTestConfigs += buildStageConfigs(
        "GB300-4_GPUs-PyTorch-PerfSanity-Warmup-Post-Merge-{split}_of_4",
        "auto:gb300-x4",
        "l0_gb300_multi_gpus_perf_sanity_warmup",
        4,
        4,
        1, true
    )
    // GLM-5.3-Flash NVFP4 modeling_v2 AgentX Pareto points (con1/con16/con32): one case per split,
    // each case every 4 post-merge builds.
    SBSASlurmTestConfigs += buildStageConfigs(
        "GB300-4_GPUs-PyTorch-PerfSanity-AgentX-GLM53-Post-Merge-{split}_of_4",
        "auto:gb300-x4",
        "l0_gb300_multi_gpus_perf_sanity_glm53_agentx",
        3,
        4,
        1, true
    )
    fullSet += SBSASlurmTestConfigs.keySet()
    SBSASlurmTestConfigs = cbtsResizeSplits(SBSASlurmTestConfigs)

    multiNodesSBSAConfigs = buildMultiNodeSBSAConfigs()
    fullSet += multiNodesSBSAConfigs.keySet()
    multiNodesSBSAConfigs = cbtsResizeSplits(multiNodesSBSAConfigs)

    if (env.targetArch == AARCH64_TRIPLE) {
        parallelJobs = SBSATestConfigs.collectEntries{key, values -> [key, [createKubernetesPodConfig(LLM_DOCKER_IMAGE, values[0], "arm64"), { attemptTag, isFinalAttempt, retryContext = null ->
            runLLMTestlistOnPlatform(pipeline, values[0], values[1], LINUX_AARCH64_CONFIG, key, values[2], values[3], false, attemptTag, isFinalAttempt, retryContext, values[4] ?: false)
        }]]}

        // Add SBSA Slurm jobs
        // singleAttempt:true disables the outer K8s pod retry; see the x86
        // SLURM closure above for the full rationale (cap nested retry budget
        // so consistently-timing-out tests don't burn ~36h on retry cascades).
        parallelSlurmJobs = SBSASlurmTestConfigs.collectEntries{key, values -> [key, [createKubernetesPodConfig(X86_64_DOCKER_IMAGE, "slurm", "amd64"), { attemptTag, isFinalAttempt, retryContext = null ->
            // attemptTag is threaded into runLLMTestlistOnSlurm as the outer
            // dispatcher pod's tag so the inner SLURM retry's postTag can't
            // collide with a previous dispatcher pod's upload. See the x86
            // SLURM closure for the full rationale.
            def config = LINUX_AARCH64_CONFIG
            if (key.contains("single-device")) {
                config = SINGLE_DEVICE_CONFIG
            }
            if (key.contains("llvm")) {
                config = LLVM_CONFIG
            }
            runLLMTestlistOnSlurm(pipeline, values[0], values[1], config, key, values[2], values[3], values[4] ?: 1, values[5] ?: 1, values[6] ?: false, false, attemptTag, values[7] ?: false, retryContext?.infraRetryMax)
        }, [singleAttempt: true, slurmDispatcher: true]]]}
        parallelJobs += parallelSlurmJobs

        // Add SBSA multi node Slurm jobs
        // singleAttempt:true disables the outer K8s pod retry; see above.
        parallelMultiNodesSBSAJobs = multiNodesSBSAConfigs.collectEntries{key, values -> [key, [createKubernetesPodConfig(X86_64_DOCKER_IMAGE, "slurm", "amd64"), { attemptTag, isFinalAttempt, retryContext = null ->
            def config = LINUX_AARCH64_CONFIG
            if (key.contains("single-device")) {
                config = SINGLE_DEVICE_CONFIG
            }
            if (key.contains("llvm")) {
                config = LLVM_CONFIG
            }
            runLLMTestlistOnSlurm(pipeline, values[0], values[1], config, key, values[2], values[3], values[4] ?: 1, values[5] ?: 2, values[6] ?: false, false, attemptTag, values[7] ?: false, retryContext?.infraRetryMax)
        }, [singleAttempt: true, slurmDispatcher: true]]]}

        parallelJobs += parallelMultiNodesSBSAJobs
    }

    docBuildSpec = createKubernetesPodConfig(LLM_DOCKER_IMAGE, "docs")
    docBuildConfigs = [
        "CPU-Build_Docs": [docBuildSpec, {
            LocalTimeout.run(pipeline, 30, "CPU-Build_Docs") {
                sh "rm -rf **/*.xml *.tar.gz"
                runLLMDocBuild(pipeline, VANILLA_CONFIG, versionOverride)
            }
        }],
    ]

    fullSet += docBuildConfigs.keySet()

    if (env.targetArch == AARCH64_TRIPLE) {
        docBuildConfigs = [:]
    }

    docBuildJobs = docBuildConfigs.collectEntries{key, values -> [key, [values[0], { attemptTag, isFinalAttempt, retryContext = null ->
        // attemptTag uniquifies the upload-once guard key and tar filename per
        // pod-launch attempt; isFinalAttempt suppresses synthetic stage-fail XML
        // and junit() on intermediate retryable infra failures.
        stage("[${key}] Run") {
            cacheErrorAndUploadResult(pipeline, "${key}", values[1], {}, true, attemptTag, isFinalAttempt, retryContext)
        }
    }]]}

    // agent-flow: pure-CPU pytest suite for the imported agent-flow sub-project.
    // It needs no GPU or TRT-LLM wheel, only its own `pip install -e agent-flow[test]`.
    // CBTS narrows this to agent-flow-only changes via
    // jenkins/scripts/cbts/cbts/rules/agent_flow.py; AGENT_FLOW_STAGE in that
    // rule MUST equal the stage name below or CBTS Layer 2 will drop it.
    agentFlowTestSpec = createKubernetesPodConfig(LLM_DOCKER_IMAGE, "agent-flow")
    // Single source of truth for the stage name: it is both the map key (which
    // cacheErrorAndUploadResult uses for the results dir it tars and feeds to
    // junit) and the name passed to runLLMAgentFlowTest (which writes
    // results.xml into that dir). If the two ever diverge, junit finds no
    // report ("No test report files were found").
    def agentFlowStageName = "CPU-AgentFlow-UnitTest"
    agentFlowTestConfigs = [
        (agentFlowStageName): [agentFlowTestSpec, {
            sh "rm -rf **/*.xml *.tar.gz"
            runLLMAgentFlowTest(pipeline, agentFlowStageName)
        }],
    ]

    fullSet += agentFlowTestConfigs.keySet()

    // agent-flow tests are architecture-independent; run them once on x86 only.
    if (env.targetArch == AARCH64_TRIPLE) {
        agentFlowTestConfigs = [:]
    }

    agentFlowTestJobs = agentFlowTestConfigs.collectEntries{key, values -> [key, [values[0], { attemptTag, isFinalAttempt, retryContext = null ->
        stage("[${key}] Run") {
            cacheErrorAndUploadResult(pipeline, "${key}", values[1], {}, false, attemptTag, isFinalAttempt, retryContext)
        }
    }]]}

    // Python version and OS for sanity check
    // Slots: [gpuType, cpuArch, isDlfw, pipInstallImage, extraPytorchInstall, platName, slurmPlatform?]
    x86SanityCheckConfigs = [
        "PY312-DLFW": [
            "B200_PCIe",
            X86_64_TRIPLE,
            true,
            DLFW_IMAGE,
            false,
            'manylinux_2_39_x86_64',
        ],
        "PY312-UB2404": [
            "A100X",
            X86_64_TRIPLE,
            false,
            UBUNTU_24_04_IMAGE,
            true, // Extra PyTorch CUDA 13 install
            'manylinux_2_28_x86_64',
        ],
        "PY314-UB2604": [
            "A10",
            X86_64_TRIPLE,
            false,
            UBUNTU_26_04_IMAGE,
            true, // Extra PyTorch CUDA 13 install
            'manylinux_2_28_x86_64',
        ],
    ]

    aarch64SanityCheckConfigs = [
        "PY312-UB2404": [
            "GB200-4_GPUs",
            AARCH64_TRIPLE,
            false,
            UBUNTU_24_04_IMAGE,
            true, // Extra PyTorch CUDA 13 install
            'manylinux_2_39_aarch64',
            "auto:gb200-x4",
        ],
        "PY314-UB2604": [
            "GB200-4_GPUs",
            AARCH64_TRIPLE,
            false,
            UBUNTU_26_04_IMAGE,
            true, // Extra PyTorch CUDA 13 install
            'manylinux_2_43_aarch64',
            "auto:gb200-x4",
        ],
        "PY312-DLFW": [
            "GB200-4_GPUs",
            AARCH64_TRIPLE,
            true,
            DLFW_IMAGE,
            false,
            'manylinux_2_39_aarch64',
            "auto:gb200-x4",
        ],
    ]

    def wheelReleaseStageName = env.targetArch == AARCH64_TRIPLE ?
        "CPU-WheelRelease-arm" : "CPU-WheelRelease-x86"
    fullSet += x86SanityCheckConfigs.collectEntries{ key, values -> [toStageName(values[0], key), null] }.keySet()
    fullSet += aarch64SanityCheckConfigs.collectEntries{ key, values -> [toStageName(values[0], key), null] }.keySet()
    fullSet += ["CPU-WheelRelease-x86", "CPU-WheelRelease-arm"]

    sanityCheckConfigs = x86SanityCheckConfigs
    if (env.targetArch == AARCH64_TRIPLE) {
        sanityCheckConfigs = aarch64SanityCheckConfigs
    }

    sanityCheckJobs = sanityCheckConfigs.collectEntries {key, values -> [toStageName(values[0], key), {
        def boltConsume = globalVars[BOLT_CONSUME_BUILD]?.toString() == "true" &&
            (boltTriples ? values[1] in boltTriples : values[1] == AARCH64_TRIPLE)
        cacheErrorAndUploadResult(pipeline, toStageName(values[0], key), {
            runPackageSanityTest(pipeline, key, values, versionOverride, boltConsume)
        }, {}, true)
    }]}

    def wheelReleaseArch = env.targetArch == AARCH64_TRIPLE ? "arm64" : "amd64"
    def wheelReleaseBoltConsume = globalVars[BOLT_CONSUME_BUILD]?.toString() == "true" &&
        (boltTriples ? env.targetArch in boltTriples : env.targetArch == AARCH64_TRIPLE)
    def wheelReleaseSpec = createKubernetesPodConfig(LLM_DOCKER_IMAGE, "package", wheelReleaseArch)
    def wheelReleaseJobs = [
        (wheelReleaseStageName): [wheelReleaseSpec, { attemptTag, isFinalAttempt, retryContext = null ->
            stage("[${wheelReleaseStageName}] Run") {
                cacheErrorAndUploadResult(pipeline, wheelReleaseStageName, {
                    runWheelRelease(pipeline, sanityCheckConfigs, versionOverride, testFilter[(IS_POST_MERGE)] ?: false, wheelReleaseBoltConsume)
                }, {}, true, attemptTag, isFinalAttempt, retryContext)
            }
        }],
    ]

    parallelJobs += docBuildJobs
    parallelJobs += sanityCheckJobs
    parallelJobs += wheelReleaseJobs
    parallelJobs += agentFlowTestJobs

    // OnDemand stages are available through --stage-list/--extra-stage only.
    multiGpuJobs = parallelJobs.findAll{(it.key =~ /\d+_GPUs/) && !it.key.contains("Post-Merge") && !it.key.contains("-OnDemand-")}
    println multiGpuJobs.keySet()
    multiGpuJobsPostMerge = parallelJobs.findAll{(it.key =~ /\d+_GPUs/) && it.key.contains("Post-Merge")}

    onDemandJobs = parallelJobs.findAll {it.key.contains("-OnDemand-")}
    postMergeJobs = parallelJobs.findAll {it.key.contains("Post-Merge")}

    // Start as a normal pre-merge job
    parallelJobsFiltered = parallelJobs - multiGpuJobs - postMergeJobs - onDemandJobs

    // Check if the multi GPU related file has changed or not. If changed, add multi GPU test stages.
    if (testFilter[(MULTI_GPU_FILE_CHANGED)]) {
        parallelJobsFiltered += multiGpuJobs
    }

    if (testFilter[(AUTO_TRIGGER_TAG_LIST)]) {
        echo "AUTO_TRIGGER_TAG_LIST mode is true. Auto trigger tags: ${testFilter[(AUTO_TRIGGER_TAG_LIST)].join(', ')}."
        def autoTriggerTagStages = [:]
        for (tag in testFilter[(AUTO_TRIGGER_TAG_LIST)]) {
            autoTriggerTagStages += (parallelJobs - onDemandJobs).findAll { it.key.contains(tag) }
        }
        parallelJobsFiltered += autoTriggerTagStages
        if (autoTriggerTagStages.size() > 0) {
            echo "Auto trigger will force run stages: ${autoTriggerTagStages.keySet().join(', ')}."
        }
        println parallelJobsFiltered.keySet()
    }

    // Check --post-merge or post-merge pipelines.
    // If true, add post-merge only test stages and multi-GPU test stages.
    if (testFilter[(IS_POST_MERGE)]) {
        parallelJobsFiltered += multiGpuJobs
        parallelJobsFiltered += postMergeJobs
    }

    // Check --skip-test, only run doc build and sanity check stages.
    if (testFilter[(ENABLE_SKIP_TEST)]) {
        echo "All test stages are skipped."
        parallelJobsFiltered = docBuildJobs + sanityCheckJobs + wheelReleaseJobs
    }

    // Check --add-multi-gpu-test, if true, add multi-GPU test stages back.
    if (testFilter[(ADD_MULTI_GPU_TEST)]) {
        parallelJobsFiltered += multiGpuJobs
    }

    // Check --only-multi-gpu-test, if true, only run multi-GPU test stages.
    if (testFilter[(ONLY_MULTI_GPU_TEST)]) {
        if (testFilter[(IS_POST_MERGE)]) {
            parallelJobsFiltered = multiGpuJobsPostMerge
        } else {
            parallelJobsFiltered = multiGpuJobs
        }
    }

    // Check --disable-multi-gpu-test, if true, remove multi-GPU test stages.
    if (testFilter[(DISABLE_MULTI_GPU_TEST)]) {
        parallelJobsFiltered -= multiGpuJobs
    }

    // Check --gpu-type, filter test stages.
    if (testFilter[(GPU_TYPE_LIST)] != null) {
        echo "Use GPU_TYPE_LIST for filtering. GPU types: ${testFilter[(GPU_TYPE_LIST)]}."
        parallelJobsFiltered = parallelJobsFiltered.findAll {it.key.tokenize('-')[0] in testFilter[(GPU_TYPE_LIST)]}
        println parallelJobsFiltered.keySet()
    }

    // Check --backend-mode, filter test stages.
    if (testFilter[(TEST_BACKEND)] != null) {
        echo "Use TEST_BACKEND for filtering. Backend mode: ${testFilter[(TEST_BACKEND)]}."
        def backendMode = testFilter[(TEST_BACKEND)].collect { it.toLowerCase() }
        def changeMap = [
            "pytorch": "-PyTorch-",
            "cpp": "-CPP-",
            "triton": "-Triton-",
            "fmha": "-FMHA-",
        ]
        def backendModeList = backendMode.collect { changeMap.get(it) }.flatten()
        def parallelJobsNoBackend = parallelJobsFiltered.findAll { key, _ ->
            !changeMap.values().any { backend -> key.contains(backend) }
        }
        def parallelJobsBackendMode = parallelJobsFiltered.findAll { key, _ ->
            backendModeList.any { backend -> key.contains(backend) }
        }
        parallelJobsFiltered = parallelJobsNoBackend + parallelJobsBackendMode
        echo "parallelJobsBackendMode: ${parallelJobsBackendMode.keySet()}"
        println parallelJobsFiltered.keySet()
    }

    if (testFilter[(ONLY_ONE_GROUP_CHANGED)] == "Docs") {
        echo "Only docs files are changed, run doc build stage only."
        parallelJobsFiltered = docBuildJobs
        println parallelJobsFiltered.keySet()
    } else if (testFilter[(ONLY_ONE_GROUP_CHANGED)] != "") {
        if (testFilter[(TEST_BACKEND)] != null) {
            echo "Force disable ONLY_ONE_GROUP_CHANGED mode. Backend mode set by flag: ${testFilter[(TEST_BACKEND)]}."
        } else {
            echo "ONLY_ONE_GROUP_CHANGED mode is true. The group is: ${testFilter[(ONLY_ONE_GROUP_CHANGED)]}."
            def excludedBackends = new HashMap()
            excludedBackends["PyTorch"] = ["-CPP-", "-FMHA-"]     // Only pytorch file change also need to run triton tests
            excludedBackends["Triton"] = ["-PyTorch-", "-CPP-", "-FMHA-"]
            excludedBackends["FMHA"] = ["-PyTorch-", "-CPP-", "-Triton-"]
            def group = testFilter[(ONLY_ONE_GROUP_CHANGED)]
            if (excludedBackends.containsKey(group)) {
                parallelJobsFiltered = parallelJobsFiltered.findAll { key, value ->
                    !excludedBackends[group].any { backend -> key.contains(backend) }
                }
            }
            println parallelJobsFiltered.keySet()
        }
    }

    // Keep manually triggered stages out of every automatic selection path.
    parallelJobsFiltered -= onDemandJobs

    // Check --stage-list, only run the stages in stage-list. Supports wildcard '*'.
    if (testFilter[TEST_STAGE_LIST] != null) {
        echo "Use TEST_STAGE_LIST for filtering. Stages: ${testFilter[(TEST_STAGE_LIST)]}."
        parallelJobsFiltered = parallelJobs.findAll { stageMatchesAnyPattern(it.key, testFilter[(TEST_STAGE_LIST)]) }
        println parallelJobsFiltered.keySet()
    }

    // Check --extra-stage, add the stages in extra-stage. Supports wildcard '*'.
    if (testFilter[EXTRA_STAGE_LIST] != null) {
        echo "Use EXTRA_STAGE_LIST for filtering. Stages: ${testFilter[(EXTRA_STAGE_LIST)]}."
        parallelJobsFiltered += parallelJobs.findAll { isExtraStage(it.key, testFilter) }
        println parallelJobsFiltered.keySet()
    }

    checkStageName(fullSet)

    if (testFilter[(TEST_STAGE_LIST)] != null) {
        checkStageNameSet(testFilter[(TEST_STAGE_LIST)], fullSet, TEST_STAGE_LIST)
    }
    if (testFilter[(EXTRA_STAGE_LIST)] != null) {
        checkStageNameSet(testFilter[(EXTRA_STAGE_LIST)], fullSet, EXTRA_STAGE_LIST)
    }

    parallelJobsFiltered = filterCbtsStageJobs(
        parallelJobsFiltered, testFilter)

    // Explicit selectors override both the post-merge perf-sanity skip and the -k_of_N build cadence.
    def postMergeBuildNumber = globalVars[POST_MERGE_BUILD_NUMBER]
    if (postMergeBuildNumber != null && !(postMergeBuildNumber.toString() ==~ /\d+/)) {
        echo "WARNING: Invalid post-merge build number '${postMergeBuildNumber}'; ignoring stage cadence."
        postMergeBuildNumber = null
    }
    def requestedStages = testFilter[TEST_STAGE_LIST] ?: []
    parallelJobsFiltered = parallelJobsFiltered.findAll { key, _ ->
        if (isExtraStage(key, testFilter) || stageMatchesAnyPattern(key, requestedStages)) {
            return true
        }
        if (testFilter[SKIP_POST_MERGE_PERF_SANITY] && key.contains("PerfSanity") && key.contains("Post-Merge")) {
            return false
        }
        def slot = key =~ /-(\d+)_of_([1-9]\d*)(-cbts)?$/
        return postMergeBuildNumber == null || !slot.find() ||
            postMergeBuildNumber.toString().toInteger() % slot.group(2).toInteger() ==
                slot.group(1).toInteger() % slot.group(2).toInteger()
    }

    if (globalVars[RUN_MODE] == "nightly_release") {
        parallelJobsFiltered = docBuildJobs + sanityCheckJobs + wheelReleaseJobs
    }

    echo "Check the passed GitLab bot testFilter parameters."
    def keysStr = parallelJobsFiltered.keySet().join(",\n")
    pipeline.echo "Now we will run stages: [\n${keysStr}\n]"
    def maintenanceConfig = globalVars[MAINTENANCE_ENTRIES] ?: [reason: "", patterns: []]
    def maintenancePatterns = maintenanceConfig.patterns ?: []
    warnUnmatchedMaintenancePatterns(
        parallelJobsFiltered.keySet(), maintenancePatterns)

    // Per-stage execution scope for infra-scoped fail-fast (runBranchesWithInfraDefer).
    // Stages with opts.slurmDispatcher or Slurm-dispatched sanity configs run through
    // a SLURM dispatcher pod, so post-retry failures can be SLURM-scoped; others are K8s.
    stageInfraScope = [:]
    def slurmSanityStages = sanityCheckConfigs.findAll { _, values ->
        values.size() > 6 && values[6]
    }.collectEntries { key, values -> [toStageName(values[0], key), null] }.keySet()
    parallelJobsFiltered = parallelJobsFiltered.collectEntries { key, values ->
        def stageOpts = (values instanceof List && values.size() >= 3 && values[2] instanceof Map) ? values[2] : [:]
        stageInfraScope[key] = (stageOpts.slurmDispatcher || key in slurmSanityStages) ? InfraFailure.SLURM : InfraFailure.K8S
        [key, {
        stage(key) {
            if (key in testFilter[REUSE_STAGE_LIST]) {
                stage("Skip - Reused") {
                    echo "Skip - Passed in the previous pipelines."
                }
            } else if (stageMatchesAnyPattern(key, maintenancePatterns)) {
                stage("Skip - Maintenance") {
                    failMaintenanceStage(key, maintenanceConfig.reason)
                }
            } else if (values instanceof List) {
                // parallelJobs entries are either [podSpec, runner] or
                // [podSpec, runner, opts] where opts is a Map passed through
                // to runKubernetesPodWithInfraRetry (e.g. singleAttempt:true
                // for SLURM dispatcher pods to disable nested pod retry).
                def opts = (values.size() >= 3 && values[2] instanceof Map) ? values[2] : [:]
                runKubernetesPodWithInfraRetry(opts, pipeline, values[0], "trt-llm", key, { attemptTag, isFinalAttempt, retryContext = null ->
                    // Carry a per-stage infra-retry override (opts.infraRetryMax) to the
                    // inner runner via retryContext -- the SLURM dispatcher's runner reads
                    // it and passes it to runLLMTestlistOnSlurm. Preserve the null default
                    // when no override is set so non-SLURM runners are unaffected.
                    def innerRetryContext = retryContext
                    if (opts.infraRetryMax != null) {
                        innerRetryContext = (retryContext ?: [:]) + [infraRetryMax: opts.infraRetryMax]
                    }
                    values[1](attemptTag, isFinalAttempt, innerRetryContext)
                })
            } else {
                values()
            }
        }
    }]}

    return parallelJobsFiltered
}



def launchTestJobsForImagesSanityCheck(pipeline, globalVars) {
    def testConfigs = [
        "NGC Devel Image amd64": [
            name: "NGC-Devel-Image-amd64-Sanity-Test",
            k8sArch: "amd64",
            wheelInstalled: false,
            config: VANILLA_CONFIG,
        ],
        "NGC Devel Image arm64": [
            name: "NGC-Devel-Image-arm64-Sanity-Test",
            k8sArch: "arm64",
            wheelInstalled: false,
            config: LINUX_AARCH64_CONFIG,
        ],
        "NGC Release Image amd64": [
            name: "NGC-Release-Image-amd64-Sanity-Test-A10",
            gpuType: "a10",
            k8sArch: "amd64",
            wheelInstalled: true,
            config: VANILLA_CONFIG,
        ],
        "NGC Release Image arm64": [
            name: "NGC-Release-Image-arm64-Sanity-Test-GB200-4_GPUs",
            gpuType: "gb200",
            k8sArch: "arm64",
            wheelInstalled: true,
            config: LINUX_AARCH64_CONFIG,
            slurmPlatform: "auto:gb200-x4",
            slurmGpuCount: 4,
        ],
    ]
    if (!ENABLE_NGC_DEVEL_IMAGE_TEST) {
        ["NGC Devel Image amd64", "NGC Devel Image arm64"].each { key ->
            testConfigs.remove(key)
        }
        echo "NGC Devel Image test is disabled."
    }
    if (!ENABLE_NGC_RELEASE_IMAGE_TEST) {
        ["NGC Release Image amd64", "NGC Release Image arm64"].each { key ->
            testConfigs.remove(key)
        }
        echo "NGC Release Image test is disabled."
    }
    // Update testConfigs image field using the map from globalVars
    testConfigs.each { key, config ->
        if (globalVars[IMAGE_KEY_TO_TAG] && globalVars[IMAGE_KEY_TO_TAG][key]) {
            config.image = globalVars[IMAGE_KEY_TO_TAG][key]
        }
    }
    // Filter out all configs that don't have image set
    testConfigs = testConfigs.findAll { key, config ->
        return config.image != null
    }
    def maintenanceConfig = globalVars[MAINTENANCE_ENTRIES] ?: [reason: "", patterns: []]
    def maintenancePatterns = maintenanceConfig.patterns ?: []
    warnUnmatchedMaintenancePatterns(
        testConfigs.values()*.name, maintenancePatterns)

    echo "Filtered test configs with images:"
    println testConfigs

    stageInfraScope = testConfigs.collectEntries { _, values ->
        [values.name, (values.wheelInstalled && values.slurmPlatform) ? InfraFailure.SLURM : InfraFailure.K8S]
    }
    def testJobs = testConfigs.collectEntries { key, values -> [values.name, {
        if (stageMatchesAnyPattern(values.name, maintenancePatterns)) {
            stage(values.name) {
                stage("Skip - Maintenance") {
                    failMaintenanceStage(values.name, maintenanceConfig.reason)
                }
            }
        } else if (values.wheelInstalled) {
            stage(values.name) {
                echo "Run ${values.name} sanity test."
                if (values.slurmPlatform) {
                    runSanityTestOnSlurm(pipeline, [
                        stageName: values.name,
                        slurmPlatform: values.slurmPlatform,
                        slurmGpuCount: values.slurmGpuCount ?: 1,
                        config: values.config,
                        k8sArch: values.k8sArch,
                        containerImage: values.image,
                        makoGpu: values.gpuType.toUpperCase(),
                        postTag: "-SubJob-TestImage",
                        sanityMode: "image",
                    ])
                    return
                }
                def imageSanitySpec = createKubernetesPodConfig(values.image, values.gpuType, values.k8sArch)
                runKubernetesPodWithInfraRetry(pipeline, imageSanitySpec, "trt-llm", values.name, { attemptTag, isFinalAttempt, retryContext = null ->
                    sh "env | sort"
                    trtllm_utils.llmExecStepWithRetry(pipeline, script: "apt-get update && apt-get install -y git rsync curl")
                    runLLMTestlistOnPlatform(pipeline, values.gpuType, "l0_sanity_check", values.config, values.name, 1, 1, true, "-SubJob-TestImage" + attemptTag, isFinalAttempt, retryContext)
                })
            }
        } else {
            stage(values.name) {
                def imageSanitySpec = createKubernetesPodConfig(values.image, "build", values.k8sArch)
                launchKubernetesStagePod(pipeline, imageSanitySpec, "trt-llm", values.name, {
                    sh "env | sort"
                    def cpuArch = values.k8sArch == "amd64" ? X86_64_TRIPLE : AARCH64_TRIPLE
                    runImageBuildCheck(pipeline, cpuArch)
                })
            }
        }
    }]}

    return testJobs
}


pipeline {
    agent {
        kubernetes ciNodePolicy.apply(createKubernetesPodConfig("", "agent"), [pipeline: "L0_Test"])
    }
    options {
        // Check the valid options at: https://www.jenkins.io/doc/book/pipeline/syntax/
        // some step like results analysis stage, does not need to check out source code
        skipDefaultCheckout()
        // to better analyze the time for each step/test
        timestamps()
        timeout(time: 24, unit: 'HOURS')
    }
    environment {
        //Workspace normally is: /home/jenkins/agent/workspace/LLM/L0_MergeRequest@tmp/
        HF_HOME="${env.WORKSPACE_TMP}/.cache/huggingface"
        CCACHE_DIR="${CCACHE_DIR}"
        GITHUB_MIRROR="https://artifactory.nvidia.com/artifactory/github-go-remote"
        PIP_INDEX_URL="https://artifactory.nvidia.com/artifactory/api/pypi/pypi-remote/simple"
        FLASHINFER_CUBINS_REPOSITORY="https://artifactory.nvidia.com/artifactory/sw-kernelinferencelibrary-generic-local/published/"
        // force datasets to be offline mode, to prevent CI jobs are downloading HF dataset causing test failures
        HF_DATASETS_OFFLINE=1
        CMAKE_POLICY_VERSION_MINIMUM="3.5"
        OPEN_SEARCH_DB_BASE_URL=credentials("open_search_db_base_url")
        OPEN_SEARCH_DB_CREDENTIALS=credentials("open_search_db_credentials")
    }
    stages {
        stage("Setup Environment")
        {
            steps
            {
                script {
                    echo "enableFailFast is: ${params.enableFailFast}"
                    echo "env.testFilter is: ${env.testFilter}"
                    testFilter = trtllm_utils.updateMapWithJson(this, testFilter, env.testFilter, "testFilter")
                    println testFilter
                    echo "env.globalVars is: ${env.globalVars}"
                    globalVars = trtllm_utils.updateMapWithJson(this, globalVars, env.globalVars, "globalVars")
                    if (!X86_64_DOCKER_IMAGE) {
                        def resolvedDockerImage = globalVars["LLM_DOCKER_IMAGE"]
                        if (!resolvedDockerImage) {
                            def imageTagsDir = "${pwd(tmp: true)}/image-tags"
                            trtllm_utils.checkoutFile(LLM_REPO, env.gitlabCommit, "jenkins/current_image_tags.properties", imageTagsDir)
                            resolvedDockerImage = readProperties(file: "${imageTagsDir}/current_image_tags.properties", interpolate: true)["LLM_DOCKER_IMAGE"]
                        }
                        if (resolvedDockerImage) {
                            X86_64_DOCKER_IMAGE = resolvedDockerImage.replace("aarch64", "x86_64").replace("sbsa", "x86_64")
                        }
                    }
                    globalVars = trtllm_utils.initializeCiBudget(this, globalVars, 24, 'HOURS', 'L0_Test')
                    globalVars[ACTION_INFO] = trtllm_utils.setupPipelineDescription(this, globalVars[ACTION_INFO])
                    // The read helper that fetchBuildArtifact unstashes on every node.
                    def fetchHelperDir = "${pwd(tmp: true)}/fetch-build-artifact"
                    trtllm_utils.checkoutFile(LLM_REPO, env.gitlabCommit, "jenkins/scripts/fetch_build_artifact.sh", fetchHelperDir)
                    dir(fetchHelperDir) {
                        stash(name: FETCH_BUILD_ARTIFACT_STASH, includes: "fetch_build_artifact.sh")
                    }
                }
            }
        }
        stage("Test") {
            steps {
                script {
                    // Default scope map; launchTestJobs and launchTestJobsForImagesSanityCheck
                    // populate per-stage scopes before runBranchesWithInfraDefer runs.
                    stageInfraScope = [:]
                    try {
                        if (env.JOB_NAME ==~ /.*BuildDockerImageSanityTest.*/) {
                            parallelJobs = launchTestJobsForImagesSanityCheck(this, globalVars)
                        } else {
                            parallelJobs = launchTestJobs(this, testFilter, globalVars)
                        }

                        singleGpuJobs = parallelJobs
                        dgxJobs = [:]

                        def testPhase2StageName = env.testPhase2StageName
                        if (testPhase2StageName) {
                            def multiGpuPattern = /\d+_GPUs/
                            singleGpuJobs = parallelJobs.findAll{!(it.key =~ multiGpuPattern)}
                            dgxJobs = parallelJobs.findAll{it.key =~ multiGpuPattern}

                            // Move approval-exempt multi-GPU stages into singleGpuJobs so they
                            // run without waiting for the multi-GPU dispatch (which requires
                            // the 'ci: full pre-merge approved' label).
                            def exemptJobs = dgxJobs.findAll { stageName, stageValue ->
                                MULTI_GPU_RUN_WITH_SINGLE.any { pattern ->
                                    stageMatchesPattern(stageName, pattern)
                                }
                            }
                            if (exemptJobs) {
                                echo "[Multi-GPU split] Moving ${exemptJobs.keySet()} to single-GPU job (approval-exempt)"
                                singleGpuJobs += exemptJobs
                                dgxJobs -= exemptJobs
                            }
                        }

                        if (env.JOB_NAME ==~ /.*Single-GPU.*/) {
                            echo "Only run single-GPU tests."
                            if (dgxJobs.size() > 0) {
                                if (globalVars[ACTION_INFO]['parents'].size() > 0) {
                                    // We add a special marker to the parent job's description.
                                    // This will be used to decide whether to run multi-GPU test stage.
                                    def parentJob = globalVars[ACTION_INFO]['parents'][-2]
                                    def archStr = (env.targetArch == X86_64_TRIPLE) ? "x86_64" : (env.targetArch == AARCH64_TRIPLE ? "SBSA" : "Unknown")
                                    trtllm_utils.appendBuildDescription(this, parentJob['name'], parentJob['build_number'], "====Require ${archStr} Multi-GPU Testing====<br/>")
                                } else {
                                    echo "No parent job found to add the special marker for executing multi-GPU test stage."
                                }
                            } else {
                                echo "Skip multi-GPU testing. No test to run."
                            }
                            if (singleGpuJobs.size() > 0) {
                                trtllm_utils.runBranchesWithInfraDefer(this, singleGpuJobs, params.enableFailFast,
                                    ENABLE_INFRA_SCOPED_FAILFAST, infraDeferPredicate(this, stageInfraScope))
                            } else if (isInfraDryRun()) {
                                error "Skip single-GPU testing. No test to run for infrastructure dry run."
                            } else {
                                echo "Skip single-GPU testing. No test to run."
                            }
                        } else if (env.JOB_NAME ==~ /.*Multi-GPU.*/) {
                            echo "Only run multi-GPU tests."
                            if (dgxJobs.size() > 0) {
                                trtllm_utils.runBranchesWithInfraDefer(this, dgxJobs, params.enableFailFast,
                                    ENABLE_INFRA_SCOPED_FAILFAST, infraDeferPredicate(this, stageInfraScope))
                            } else {
                                error "Skip multi-GPU testing. No test to run."
                            }
                        } else {
                            if (singleGpuJobs.size() > 0) {
                                trtllm_utils.runBranchesWithInfraDefer(this, singleGpuJobs, params.enableFailFast,
                                    ENABLE_INFRA_SCOPED_FAILFAST, infraDeferPredicate(this, stageInfraScope))
                            } else {
                                echo "Skip single-GPU testing. No test to run."
                            }

                            if (dgxJobs.size() > 0) {
                                stage(testPhase2StageName) {
                                    trtllm_utils.runBranchesWithInfraDefer(this, dgxJobs, params.enableFailFast,
                                    ENABLE_INFRA_SCOPED_FAILFAST, infraDeferPredicate(this, stageInfraScope))
                                }
                            }
                        }
                    } finally {
                        // Backstop: reclaim any SLURM job / Jenkins node left orphaned
                        // by a dispatcher-pod death whose in-catch finalize did not run
                        // or failed. Best-effort; never fails the build.
                        try {
                            sweepOrphanedSlurmResources(this)
                        } catch (Exception sweepErr) {
                            echo "[SLURM-FINALIZER] post-build sweep error: ${sweepErr}"
                        }
                        appendMaintenanceSummary(globalVars)
                    }
                }
            }
        } // Test stage
    } // stages
} // pipeline
