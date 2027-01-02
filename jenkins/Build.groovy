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
import com.nvidia.bloom.FailureEvidenceCollector
import trtllm.FailureClassifier
import trtllm.exceptions.InfraFailure

// LLM repository configuration
withCredentials([string(credentialsId: 'default-llm-repo', variable: 'DEFAULT_LLM_REPO')]) {
    LLM_REPO = env.gitlabSourceRepoHttpUrl ? env.gitlabSourceRepoHttpUrl : "${DEFAULT_LLM_REPO}"
}
LLM_ROOT = "llm"

ARTIFACT_PATH = env.artifactPath ? env.artifactPath : "sw-tensorrt-generic/llm-artifacts/${JOB_NAME}/${BUILD_NUMBER}"
UPLOAD_PATH = env.uploadPath ? env.uploadPath : "sw-tensorrt-generic/llm-artifacts/${JOB_NAME}/${BUILD_NUMBER}"

// Build artifacts (build_info.txt, packaged builds, waive_list/) are published to and read from
// artifactory.nvidia.com alone, the location that the shared library names "aws".
// The shared library holds the locations' settings: localRepo is the local repository that the
// copy API works on, and credential is the identity that publishes to the location.
LLM_ARTIFACTS_LOCATIONS = trtllm_utils.llmArtifactsLocations()

X86_64_TRIPLE = "x86_64-linux-gnu"
AARCH64_TRIPLE = "aarch64-linux-gnu"

LLM_DOCKER_IMAGE = env.dockerImage

// Always use x86_64 image for agent
AGENT_IMAGE = env.dockerImage.replace("aarch64", "x86_64").replace("sbsa", "x86_64")

// K8s secret in namespace sw-tensorrt for pulling from artifactory.nvidia.com
ARTIFACTORY_IMAGE_PULL_SECRET = "trtllm-artifactory"

POD_TIMEOUT_SECONDS_BUILD = env.podTimeoutSeconds ? env.podTimeoutSeconds : "43200"

// Infra-scoped fail-fast master switch (mirrors L0_Test.groovy). When true, a
// build branch whose failure classifies as a positive K8s infra abort (via
// FailureClassifier.isDeferrableInfra) is recorded and swallowed -- its sibling
// build branches keep running instead of being SIGTERMed by failFast -- and a
// build job that saw only infra aborts (no genuine build failure) resolves to
// UNSTABLE (infra-incomplete) instead of FAILURE, so the parent layer
// (L0_MergeRequest.launchJob) can skip this arch's test consumers without
// cancelling the healthy sibling architecture. When false, every failure
// rethrows and the original bare-boolean fail-fast is fully restored. Build
// stages run only on K8s builders, so K8s is the only infra scope deferred here.
//
// Overridable without a code change by setting the ENABLE_INFRA_SCOPED_FAILFAST
// env var on the job. Env values are strings ("false" is truthy in Groovy), so
// the override goes through toBoolean() rather than the bare elvis.
ENABLE_INFRA_SCOPED_FAILFAST = env.ENABLE_INFRA_SCOPED_FAILFAST ? env.ENABLE_INFRA_SCOPED_FAILFAST.toBoolean() : true

// BOLT consume: re-BOLT the packed tarball in place with the branch's latest
// promoted profile bundle, so the uploaded artifact (and every downstream test)
// exercises the bolted binaries. Resolution order mirrors BuildDockerImage.groovy's
// bolt toggles -- the `boltConsume` job parameter the parent pipeline
// (L0_MergeRequest.groovy) passes down, then the `BOLT_CONSUME` env var this gate
// was keyed on before it became a real parameter, so a job-level env override keeps
// working. This job declares no `parameters {}` block (its inputs are defined on the
// Jenkins job config and surface as both `params.X` and `env.X`), so `boltConsume`
// must be declared there as a boolean parameter defaulting to false. Until it is,
// the parameter is simply absent and this stays false.
BOLT_CONSUME_ENABLED = (params.boltConsume ?: env.boltConsume ?: env.BOLT_CONSUME ?: "false").toString() == "true"
// Publish the BOLTed build BESIDE an untouched canonical tarball instead of
// replacing canonical with it. Set by the post-merge launch, where canonical is
// BoltProfileGen's input and must stay un-BOLTed. Same resolution order as above.
BOLT_PUBLISH_VARIANT = (params.boltPublishVariant ?: env.boltPublishVariant ?: "false").toString() == "true"
// The profile bundle this pipeline pinned, or "" for whatever `latest` is now.
// A BINDING variable, not a local: `globalVars` is a parameter of launchStages and
// is not in scope inside applyLatestBolt, so the value is hoisted here the same way
// BOLT_CONSUME_ENABLED is.
BOLT_PINNED_REF = (params.boltProfileRef ?: env.boltProfileRef ?: "").toString()
// The branch the pin was resolved against. Only ever set together with the ref,
// and authoritative when set -- see the hoist in launchStages.
BOLT_PINNED_BRANCH = ""
// The triples BOLT consume applies to, comma separated, hoisted from globalVars
// in launchStages. This job runs for both architectures, so the scope has to be
// stated rather than inferred; see applyLatestBolt. Empty means unrestricted,
// which is the behaviour for a job run directly instead of from the pipeline.
BOLT_CONSUME_TRIPLES = ""
// Whether the wheel is packed without compression, hoisted from globalVars in
// launchStages the same way BOLT_CONSUME_ENABLED is. Only the parent pipeline
// turns it on, for builds whose wheel reaches the tests only inside the tarball.
STORED_WHEEL_ENABLED = false

// Default-false gate hoisted from globalVars.cbts_native_coverage_collection so canonical builds
// extract and reuse native build-graph sidecars only when enabled by the parent post-merge pipeline.
@Field
boolean CBTS_NATIVE_COLLECTION_FLAG = false

// In the CUDA base image, /bin/sh is the image's sh-wrap: it execs dash when
// _CUDA_COMPAT_STATUS is set, and otherwise bash with the start-up scripts in BASH_ENV
// (/etc/bash.bashrc, which sources docker/common/sh_env_wrapper.sh). On build pods,
// which have no GPU, those scripts leave the variable unset, so each of the thousands
// of commands ninja runs through /bin/sh would repeat them. A build command that starts
// with this runs in a shell that has been through the scripts once; its child shells
// start as dash and inherit the environment they prepared. This can go once the
// image's shell init exports the variable on hosts without a GPU as well.
@Field
def SKIP_CHILD_SHELL_INIT = "export _CUDA_COMPAT_STATUS='skipped on build pods'"

// Literals for easier access.
@Field
def WHEEL_EXTRA_ARGS = "extraArgs"

@Field
def TARNAME = "tarName"

@Field
def BUILD_JOBS_FOR_CONFIG = "buildJobsForConfig"

@Field
def CPP_TEST_BUNDLE = "cppTestBundle"

@Field
def X86_64_WHEEL_ARCHS = "80;86;89;90;100;103;107;120"

@Field
def AARCH64_WHEEL_ARCHS = "90;100;103;107;120;121"

@Field
def CONFIG_LINUX_X86_64_VANILLA = "linux_x86_64_Vanilla"

@Field
def CONFIG_LINUX_X86_64_SINGLE_DEVICE = "linux_x86_64_SingleDevice"

@Field
def CONFIG_LINUX_X86_64_LLVM = "linux_x86_64_LLVM"

@Field
def CONFIG_LINUX_AARCH64 = "linux_aarch64"

@Field
def CONFIG_LINUX_AARCH64_LLVM = "linux_aarch64_LLVM"

@Field
def CONFIG_LINUX_X86_64_WHEEL_PY312 = "linux_x86_64_WheelPy312"

@Field
def CONFIG_LINUX_X86_64_WHEEL_PY314 = "linux_x86_64_WheelPy314"

@Field
def CONFIG_LINUX_AARCH64_WHEEL_PY312 = "linux_aarch64_WheelPy312"

@Field
def CONFIG_LINUX_AARCH64_WHEEL_PY314 = "linux_aarch64_WheelPy314"


@Field
def BUILD_CONFIGS = [
  // Vanilla TARNAME is used for packaging in runLLMPackage
  // cmake-vars cannot be empty, so passing (default) multi-device configuration.
  (CONFIG_LINUX_X86_64_VANILLA) : [
    (CPP_TEST_BUNDLE): true,
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars ENABLE_MULTI_DEVICE=1 --nixl_root /opt/nvidia/nvda_nixl --mooncake_root /usr/local/Mooncake --micro_benchmarks",
    (TARNAME) : "TensorRT-LLM.tar.gz",
    pythonTag: "cp312",
    platformTag: "manylinux_2_39_x86_64",
    wheelDirectory: "dlfw/",
    typeCheck: true,
  ],
  (CONFIG_LINUX_X86_64_SINGLE_DEVICE) : [
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars ENABLE_MULTI_DEVICE=0 --extra-cmake-vars ENABLE_UCX=0 --micro_benchmarks",
    (TARNAME) : "single-device-TensorRT-LLM.tar.gz",
  ],
  (CONFIG_LINUX_X86_64_LLVM) : [
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars ENABLE_MULTI_DEVICE=1 --micro_benchmarks -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_HOST_COMPILER=clang -DCMAKE_LINKER_TYPE=LLD",
    (TARNAME) : "llvm-TensorRT-LLM.tar.gz",
  ],
  (CONFIG_LINUX_AARCH64): [
    (WHEEL_EXTRA_ARGS) : "--nixl_root /opt/nvidia/nvda_nixl --mooncake_root /usr/local/Mooncake",
    (TARNAME) : "TensorRT-LLM-GH200.tar.gz",
    (BUILD_JOBS_FOR_CONFIG): "8", // TODO: Remove after fix the build OOM issue on SBSA
    pythonTag: "cp312",
    platformTag: "manylinux_2_39_aarch64",
    wheelDirectory: "dlfw/",
  ],
  (CONFIG_LINUX_AARCH64_LLVM) : [
    (WHEEL_EXTRA_ARGS) : "-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_HOST_COMPILER=clang -DCMAKE_LINKER_TYPE=LLD",
    (TARNAME) : "llvm-TensorRT-LLM-GH200.tar.gz",
    (BUILD_JOBS_FOR_CONFIG): "8", // TODO: Remove after fix the build OOM issue on SBSA
  ],
  (CONFIG_LINUX_X86_64_WHEEL_PY312): [
    (WHEEL_EXTRA_ARGS): "--nixl_root /opt/nvidia/nvda_nixl",
    pythonTag: "cp312",
    platformTag: "manylinux_2_28_x86_64",
    reinstallDependencies: true,
    wheelDirectory: "",
    imageKey: "LLM_ROCKYLINUX8_PY312_DOCKER_IMAGE",
    imageParameter: "wheelDockerImagePy312",
  ],
  (CONFIG_LINUX_X86_64_WHEEL_PY314): [
    (WHEEL_EXTRA_ARGS): "--nixl_root /opt/nvidia/nvda_nixl",
    pythonTag: "cp314",
    platformTag: "manylinux_2_28_x86_64",
    reinstallDependencies: true,
    wheelDirectory: "",
    imageKey: "LLM_ROCKYLINUX8_PY314_DOCKER_IMAGE",
  ],
  (CONFIG_LINUX_AARCH64_WHEEL_PY312): [
    (WHEEL_EXTRA_ARGS): "--nixl_root /opt/nvidia/nvda_nixl",
    pythonTag: "cp312",
    platformTag: "manylinux_2_39_aarch64",
    wheelDirectory: "",
    imageKey: "LLM_SBSA_WHEEL_DOCKER_IMAGE",
    imageParameter: "wheelDockerImage",
  ],
  (CONFIG_LINUX_AARCH64_WHEEL_PY314): [
    (WHEEL_EXTRA_ARGS): "--nixl_root /opt/nvidia/nvda_nixl",
    pythonTag: "cp314",
    platformTag: "manylinux_2_43_aarch64",
    wheelDirectory: "",
    imageKey: "LLM_SBSA_WHEEL_PY314_DOCKER_IMAGE",
  ],
]

@Field
def GITHUB_PR_API_URL = "github_pr_api_url"
@Field
def CACHED_CHANGED_FILE_LIST = "cached_changed_file_list"
@Field
def ACTION_INFO = "action_info"
@Field
def TRTLLM_VERSION_OVERRIDE = "trtllm_version_override"
@Field
def BOLT_CONSUME_BUILD = "bolt_consume_build"
@Field
def BOLT_PROFILE_REF = "bolt_profile_ref"
@Field
def BOLT_PUBLISH_VARIANT_KEY = "bolt_publish_variant"
@Field
def BOLT_PROFILE_BRANCH = "bolt_profile_branch"
@Field
def BOLT_CONSUME_TRIPLES_KEY = "bolt_consume_triples"
@Field
def STORED_WHEEL_BUILD = "stored_wheel_build"
@Field
def CBTS_NATIVE_COVERAGE_COLLECTION = "cbts_native_coverage_collection"
def globalVars = [
    (GITHUB_PR_API_URL): null,
    (CACHED_CHANGED_FILE_LIST): null,
    (ACTION_INFO): null,
    (TRTLLM_VERSION_OVERRIDE): null,
    // Pre-declared so updateMapWithJson() populates it from the parent's globalVars:
    // that helper only updates keys already present in the target map, so a key that
    // is absent here (like this one previously) is silently dropped during the merge.
    (BOLT_CONSUME_BUILD): false,
    // Pre-declared so updateMapWithJson() populates it from the parent: that
    // helper only updates keys already present here, so an absent key is
    // silently dropped -- which for this one would mean running unpinned
    // without saying so.
    (BOLT_PROFILE_REF): "",
    (BOLT_PUBLISH_VARIANT_KEY): false,
    (BOLT_PROFILE_BRANCH): "",
    (BOLT_CONSUME_TRIPLES_KEY): "",
    // Pre-declared so updateMapWithJson() populates it from the parent.
    (STORED_WHEEL_BUILD): false,
    LLM_ROCKYLINUX8_PY312_DOCKER_IMAGE: null,
    LLM_ROCKYLINUX8_PY314_DOCKER_IMAGE: null,
    LLM_SBSA_WHEEL_DOCKER_IMAGE: null,
    LLM_SBSA_WHEEL_PY314_DOCKER_IMAGE: null,
    (CBTS_NATIVE_COVERAGE_COLLECTION): false,
]

// TODO: Move common variables to an unified location
BUILD_CORES_REQUEST = "8"
BUILD_CORES_LIMIT = "8"
BUILD_MEMORY_REQUEST = "24Gi"
BUILD_MEMORY_LIMIT = "96Gi"
BUILD_JOBS = "8"

// FailureClassifier catalog ids that make a failed wheel build worth retrying.
// Add an id here to retry on that failure. Each retry halves -j (down to
// BUILD_RETRY_MIN_JOBS), which is what helps the memory-exhaustion ids.
BUILD_RETRY_QUERY_IDS = ["build-oom"]
BUILD_RETRY_MAX_RETRIES = 2
BUILD_RETRY_MIN_JOBS = 2

TESTER_CORES = "12"
TESTER_MEMORY = "96Gi"

CCACHE_DIR = params.targetArch == AARCH64_TRIPLE ?
    "/mnt/sw-tensorrt-pvc/scratch.trt_ccache/llm_ccache_aarch64" :
    "/mnt/sw-tensorrt-pvc/scratch.trt_ccache/llm_ccache"


def createKubernetesPodConfig(image, type, arch = "amd64", stageName = null)
{
    def targetCould = "kubernetes-cpu"
    def selectors = """
                  nvidia.com/node_type: builder
                  kubernetes.io/os: linux
                  kubernetes.io/arch: ${arch}"""
    def containerConfig = ""
    def nodeLabelPrefix = ""

    def jnlpImageName = arch == "arm64" ?
        "custom_jnlp_images_arm_linux:jdk17" :
        "custom_jnlp_images_amd_linux:jdk17-java4shell-fix"
    def jnlpImage = "artifactory.pdx.nvidia.com/sw-ipp-blossom-sre-docker-local/lambda/${jnlpImageName}"

    switch(type)
    {
    case "build":
    case "build-debug":
        // The Debug build uses more memory than the other wheel builds.
        def buildMemoryRequest = type == "build-debug" ? "48Gi" : BUILD_MEMORY_REQUEST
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
                        cpu: ${BUILD_CORES_REQUEST}
                        memory: ${buildMemoryRequest}
                        ephemeral-storage: 200Gi
                      limits:
                        cpu: ${BUILD_CORES_LIMIT}
                        memory: ${BUILD_MEMORY_LIMIT}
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
                        memory: 2Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '1'
                        memory: 2Gi
                        ephemeral-storage: 25Gi
                    imagePullPolicy: Always"""
        nodeLabelPrefix = "cpu"
        break
    }
    def nodeLabel = trtllm_utils.generateNodeLabel(nodeLabelPrefix)
    def pvcVolume = """
                - name: sw-tensorrt-pvc
                  persistentVolumeClaim:
                    claimName: sw-tensorrt-pvc
    """
    def podConfig = [
        cloud: targetCould,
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
                  - name: jnlp
                    image: ${jnlpImage}
                    args: ['\$(JENKINS_SECRET)', '\$(JENKINS_NAME)']
                    resources:
                      requests:
                        cpu: '1'
                        memory: 4Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '2'
                        memory: 4Gi
                        ephemeral-storage: 25Gi
                qosClass: Guaranteed
                volumes:
                ${pvcVolume}
        """.stripIndent(),
    ]

    return ciNodePolicy.apply(podConfig, [pipeline: "Build", stage: stageName])
}

def echoNodeAndGpuInfo(pipeline, stageName)
{
    String hostNodeName = sh(script: 'echo $HOST_NODE_NAME', returnStdout: true)
    String gpuUuids = pipeline.sh(script: "nvidia-smi -q | grep \"GPU UUID\" | awk '{print \$4}' | tr '\n' ',' || true", returnStdout: true)
    pipeline.echo "HOST_NODE_NAME = ${hostNodeName} ; GPU_UUIDS = ${gpuUuids} ; STAGE_NAME = ${stageName}"
}

// Sends a HEAD or POST request and returns its HTTP status, or "000" when no response arrived.
// curl takes the credentials for the request's host from netrcPath. HEAD asks Artifactory to
// answer itself rather than redirect to a CDN.
def artifactoryRequestStatus(String method, String url, String netrcPath)
{
    def status = ""
    withEnv([
        "ARTIFACTORY_REQUEST_METHOD=${method}",
        "ARTIFACTORY_REQUEST_URL=${url}",
        "ARTIFACTORY_REQUEST_NETRC=${netrcPath}",
    ]) {
        status = sh(label: "Artifactory ${method}", returnStdout: true, script: '''
            set +x
            set -- -sS -o /dev/null -w '%{http_code}' --max-time 300 --netrc-file "$ARTIFACTORY_REQUEST_NETRC"
            if [ "$ARTIFACTORY_REQUEST_METHOD" = HEAD ]; then
                set -- "$@" --head -H 'X-JFrog-Download-Redirect-To: None'
            else
                set -- "$@" --request "$ARTIFACTORY_REQUEST_METHOD"
            fi
            curl "$@" "$ARTIFACTORY_REQUEST_URL" || true
        ''').trim()
    }
    return status
}

// Describes a failed Artifactory request. status is the HTTP status, or "000" when no response
// arrived. A 401 or 403 names the credential that was sent and the permission that the request
// needs ("read" or "deploy").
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

// Whether a file of an earlier build is on artifactory.nvidia.com: true on HTTP 200, false on
// 404. Any other answer raises an error. The request carries the publishing credential in
// netrcPath.
def cachedArtifactExists(String legacyPath, String netrcPath)
{
    def url = trtllm_utils.llmArtifactsUrl("aws", legacyPath).replace("+", "%2B")
    def status = artifactoryRequestStatus("HEAD", url, netrcPath)
    echo "Cached artifact ${url}: HTTP status ${status}"
    if (status == "200") {
        return true
    }
    if (status == "404") {
        return false
    }
    error(artifactoryFailureMessage("aws", trtllm_utils.llmArtifactsRepoPath("aws", legacyPath), status, "read"))
}

// Whether a cached wheel on artifactory.nvidia.com carries the BOLT metadata required by this run.
// Returns false on HTTP 404 (no properties on the artifact) or mismatched bolt.applied / bolt.ref.
def cachedWheelHasRequiredBolt(String sourcePath, String netrcPath)
{
    def url = "${LLM_ARTIFACTS_LOCATIONS.aws.root}/api/storage/${sourcePath.replace('+', '%2B')}?properties"
    def propsFile = "${pwd(tmp: true)}/cached-wheel-props-${UUID.randomUUID().toString()}.json"
    try {
        def status = ""
        withEnv([
            "ARTIFACTORY_REQUEST_URL=${url}",
            "ARTIFACTORY_REQUEST_NETRC=${netrcPath}",
            "ARTIFACTORY_PROPS_OUT=${propsFile}",
        ]) {
            status = sh(label: "Artifactory GET properties", returnStdout: true, script: '''
                set +x
                curl -sS -o "$ARTIFACTORY_PROPS_OUT" -w '%{http_code}' --max-time 300 \
                    --netrc-file "$ARTIFACTORY_REQUEST_NETRC" "$ARTIFACTORY_REQUEST_URL" || true
            ''').trim()
        }
        echo "Cached artifact properties ${url}: HTTP status ${status}"
        if (status == "404") {
            return false
        }
        if (status != "200") {
            error(artifactoryFailureMessage("aws", sourcePath, status, "read"))
        }
        def props = readJSON(file: propsFile, returnPojo: true).properties
        return (props?.get('bolt.applied')?.contains('true') ?: false) &&
            (!BOLT_PINNED_REF || (props?.get('bolt.ref')?.contains(BOLT_PINNED_REF) ?: false))
    } finally {
        sh(label: "Remove Artifactory properties file", script: "rm -f '${propsFile}'")
    }
}

// Maps a canonical packaged build tarball name to its CBTS host architecture, or "" for
// noncanonical archives (SingleDevice, LLVM, Debug) that must not publish host build graphs.
def cbtsGraphArchForTar(String tarName)
{
    if (tarName == "TensorRT-LLM.tar.gz") {
        return "x86_64"
    }
    if (tarName == "TensorRT-LLM-GH200.tar.gz") {
        return "aarch64"
    }
    return ""
}

// Extracts the trimmed `commit=<sha>` value from a `build_info.txt` payload, or "" if absent.
def parseCommitFromBuildInfoText(String text)
{
    if (!text) {
        return ""
    }
    for (rawLine in text.readLines()) {
        int eqIdx = rawLine.indexOf('=')
        if (eqIdx > 0) {
            def key = rawLine.substring(0, eqIdx).trim()
            def val = rawLine.substring(eqIdx + 1).trim()
            if (key == "commit" && val) {
                return val
            }
        }
    }
    return ""
}

// Verifies that the reused build's `build_info.txt` records the exact expected commit before
// republishing its standalone CBTS native build graph sidecar; never fails wheel reuse.
def verifyCachedBuildCommitMatches(String reuseArtifactPath, String expectedCommit, String netrcPath)
{
    def expected = (expectedCommit ?: "").trim()
    def cleanReusePath = (reuseArtifactPath ?: "").toString().replaceAll('/+$', '')
    if (!expected || !cleanReusePath) {
        echo "WARNING: Missing expected commit or reuseArtifactPath; skipping cached CBTS native build graph copy."
        return false
    }
    def buildInfoLegacyPath = "${cleanReusePath}/build_info.txt"
    def buildInfoUrl = trtllm_utils.llmArtifactsUrl("aws", buildInfoLegacyPath)
    def buildInfoTmp = ""
    try {
        buildInfoTmp = "${pwd(tmp: true)}/cached-build-info-${UUID.randomUUID().toString()}.txt"
        def status = ""
        withEnv([
            "ARTIFACTORY_REQUEST_URL=${buildInfoUrl}",
            "ARTIFACTORY_REQUEST_NETRC=${netrcPath}",
            "ARTIFACTORY_BUILD_INFO_FILE=${buildInfoTmp}",
        ]) {
            status = sh(label: "Read cached build_info.txt", returnStdout: true, script: '''
                set +x
                rm -f "$ARTIFACTORY_BUILD_INFO_FILE"
                curl -q -sS --location --connect-timeout 30 --max-time 60 \
                    --netrc-file "$ARTIFACTORY_REQUEST_NETRC" \
                    -o "$ARTIFACTORY_BUILD_INFO_FILE" -w '%{http_code}' \
                    "$ARTIFACTORY_REQUEST_URL" || true
            ''').trim()
        }
        if (status == "200" && fileExists(buildInfoTmp)) {
            def cachedCommit = parseCommitFromBuildInfoText(readFile(file: buildInfoTmp))
            if (!cachedCommit) {
                echo "WARNING: Cached build_info.txt at ${buildInfoLegacyPath} has no commit= entry; skipping unverified CBTS native build graph copy."
                return false
            }
            if (!cachedCommit.equalsIgnoreCase(expected)) {
                echo "WARNING: Cached build commit (${cachedCommit}) at ${buildInfoLegacyPath} does not match expected commit (${expected}); skipping stale CBTS native build graph copy."
                return false
            }
            echo "Verified cached build_info.txt commit=${cachedCommit} matches ${expected}; checking CBTS native build graph sidecar."
            return true
        }
        if (status == "404") {
            echo "WARNING: Cached build_info.txt absent at ${buildInfoLegacyPath} (HTTP 404); skipping unverified CBTS native build graph copy."
            return false
        }
        echo "WARNING: Cached build_info.txt check at ${buildInfoLegacyPath} answered HTTP ${status} (non-fatal); skipping unverified CBTS native build graph copy."
        return false
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "WARNING: Cached build_info.txt verification failed (non-fatal): ${e}; skipping cached CBTS native build graph copy."
        return false
    } finally {
        if (buildInfoTmp) {
            try {
                def rmRc = sh(
                    label: "Remove temporary cached build_info.txt",
                    returnStatus: true,
                    script: "rm -f '${buildInfoTmp}'"
                )
                if (rmRc != 0) {
                    echo "WARNING: Failed to remove temporary cached build_info.txt '${buildInfoTmp}' (rc=${rmRc})"
                }
            } catch (InterruptedException e) {
                throw e
            } catch (Exception e) {
                echo "WARNING: Failed to remove temporary cached build_info.txt '${buildInfoTmp}' (non-fatal): ${e}"
            }
        }
    }
}

// Returns the standalone CBTS build-graph sidecar map for canonical builds when official
// post-merge collection is enabled, keeping the graph out of the main wheel artifacts map.
def cbtsSidecarArtifactsForBuild(Map artifacts)
{
    if (!CBTS_NATIVE_COLLECTION_FLAG || !artifacts) {
        return [:]
    }
    def sidecars = [:]
    for (entry in artifacts) {
        def cbtsGraphArch = cbtsGraphArchForTar(entry.key.toString())
        if (cbtsGraphArch) {
            sidecars["cbts-coverage/native_build_graph_${cbtsGraphArch}.json.gz"] =
                "cbts_native_build_graph_${cbtsGraphArch}.json.gz"
        }
    }
    return sidecars
}

// Copies an earlier build's packaged builds into this run's directory on artifactory.nvidia.com,
// with the copy API of that instance. When one of them is absent there, the run rebuilds.
def copyCachedArtifacts(stageName, reuseArtifactPath, artifacts)
{
    def reused = false
    stage(stageName) {
        def sourceRoot = reuseArtifactPath
        def targetRoot = ""
        def copyApi = "${LLM_ARTIFACTS_LOCATIONS.aws.root}/api/copy"
        def netrcPath = ""
        try {
            catchError(
                buildResult: 'SUCCESS',
                stageResult: 'UNSTABLE',
                catchInterruptions: false) {
                sourceRoot = trtllm_utils.llmArtifactsLocalRepoPath("aws", reuseArtifactPath)
                targetRoot = trtllm_utils.llmArtifactsLocalRepoPath("aws", UPLOAD_PATH)
                // The publishing credential copies.
                netrcPath = "${pwd(tmp: true)}/artifactory-netrc-${UUID.randomUUID().toString()}"
                trtllm_utils.writeArtifactoryNetrc(netrcPath)
                def absent = []
                def artifactKeys = artifacts.keySet().toList()
                for (artifactKey in artifactKeys) {
                    def legacyPath = "${reuseArtifactPath}/${artifactKey}"
                    if (!cachedArtifactExists(legacyPath, netrcPath)) {
                        absent.add(legacyPath)
                        continue
                    }
                    def spec = artifacts[artifactKey]
                    if (spec instanceof Map && spec.requireBolt) {
                        def sourcePath = "${sourceRoot}/${artifactKey}"
                        if (!cachedWheelHasRequiredBolt(sourcePath, netrcPath)) {
                            absent.add("${legacyPath} (missing required BOLT metadata)")
                        }
                    }
                }
                if (absent) {
                    error("Cached artifacts are not reusable on aws: ${absent.join(', ')}")
                }
                for (artifactKey in artifactKeys) {
                    def sourcePath = "${sourceRoot}/${artifactKey}"
                    def targetPath = "${targetRoot}/${artifactKey}"
                    echo "Copying cached artifact ${sourcePath} to ${targetPath}"
                    def status = artifactoryRequestStatus(
                        "POST",
                        "${copyApi}/${sourcePath.replace('+', '%2B')}?to=/${targetPath.replace('+', '%2B')}",
                        netrcPath)
                    if (!(status ==~ /2\d\d/)) {
                        error(artifactoryFailureMessage("aws", targetPath, status, "deploy"))
                    }
                }
                reused = true
            }
            if (reused) {
                def cbtsSidecars = cbtsSidecarArtifactsForBuild(artifacts)
                def cleanReusePath = reuseArtifactPath.toString().replaceAll('/+$', '')
                if (cbtsSidecars && verifyCachedBuildCommitMatches(cleanReusePath, env.gitlabCommit, netrcPath)) {
                    for (sidecar in cbtsSidecars) {
                        try {
                            def sidecarSource = "${sourceRoot}/${sidecar.key}"
                            def sidecarTarget = "${targetRoot}/${sidecar.key}"
                            if (sidecarSource == sidecarTarget) {
                                echo "Cached CBTS native build graph already at ${sidecarTarget}; skipping self-copy."
                                continue
                            }
                            echo "Copying cached CBTS native build graph ${sidecarSource} to ${sidecarTarget}"
                            def copyStatus = artifactoryRequestStatus(
                                "POST",
                                "${copyApi}/${sidecarSource.replace('+', '%2B')}?to=/${sidecarTarget.replace('+', '%2B')}",
                                netrcPath
                            )
                            if (copyStatus == "404") {
                                echo "Cached CBTS native build graph absent at ${cleanReusePath}/${sidecar.key} (HTTP 404); reusing cached wheel without rebuild."
                            } else if (!(copyStatus ==~ /2\d\d/)) {
                                echo "WARNING: Cached CBTS native build graph copy to ${sidecarTarget} answered HTTP ${copyStatus} (non-fatal); reusing cached wheel without graph."
                            }
                        } catch (InterruptedException e) {
                            throw e
                        } catch (Exception e) {
                            echo "WARNING: Cached CBTS native build graph copy skipped (non-fatal): ${e}"
                        }
                    }
                }
            }
        } finally {
            if (netrcPath) {
                sh(label: "Remove Artifactory netrc", script: "rm -f '${netrcPath}'")
            }
        }
        if (!reused) {
            echo "Failed to copy cached artifacts from ${sourceRoot}; need rebuild."
        }
    }
    return reused
}

// artifacts maps an upload name to either a local path, or a Map of
// [path: <local path>, props: <"k=v;k=v" or null>] when the object needs
// Artifactory properties attached. Properties are set in the same request as the
// upload, so metadata and bytes cannot disagree.
def uploadArtifacts(artifacts, prefix, retryTimes, serverId)
{
    for (it in artifacts) {
        def uploadpath = it.key
        def filepath = it.value instanceof Map ? it.value.path : it.value
        def props = it.value instanceof Map ? it.value.props : null
        def propsField = props ? ",\n                        \"props\": \"${props}\"" : ""
        def flatField = it.value instanceof Map && it.value.flat ? ",\n                        \"flat\": \"true\"" : ""
        def spec = """{
                    "files": [
                        {
                        "pattern": "${filepath}",
                        "target": "${prefix}/${uploadpath}"${propsField}${flatField}
                        }
                    ]
                }"""
        echo "Uploading ${filepath} as ${uploadpath}. Spec: ${spec}"
        trtllm_utils.llmRetry(retryTimes, "uploadArtifacts", {
            rtUpload (
                serverId: serverId,
                spec: spec,
            )
        })
    }
}

// Publishes the packaged builds to artifactory.nvidia.com: the layout path of UPLOAD_PATH in
// sw-tensorrt-llm-generic-local, through server 'ArtifactoryAws', which must be defined first.
def uploadPackagedBuilds(artifacts)
{
    try {
        uploadArtifacts(artifacts, trtllm_utils.llmArtifactsRepoPath("aws", UPLOAD_PATH), 2, 'ArtifactoryAws')
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        // The plugin reports an HTTP 401 or 403 only in its own log, so name the credential here.
        echo "Upload to artifactory.nvidia.com failed using credential 'aws-artifactory-credentials'. If the upload log above reports HTTP 401 or 403, the Artifactory access token in that credential needs renewal or lacks deploy permission on sw-tensorrt-llm-generic-local."
        throw e
    }
}

// Publishes standalone CBTS sidecar artifacts (such as native_build_graph_<arch>.json.gz)
// without failing or marking unstable the packaged wheel build on a graph-only upload error.
def uploadCbtsSidecarArtifacts(Map cbtsSidecarArtifacts)
{
    if (!cbtsSidecarArtifacts) {
        return
    }
    try {
        def existingSidecars = cbtsSidecarArtifacts.findAll { _, localPath ->
            fileExists(localPath.toString())
        }
        if (!existingSidecars) {
            return
        }
        uploadArtifacts(
            existingSidecars,
            trtllm_utils.llmArtifactsRepoPath("aws", UPLOAD_PATH),
            2,
            'ArtifactoryAws'
        )
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        echo "WARNING: CBTS native build graph upload failed (non-fatal): ${e}"
    }
}

def buildOrCache(pipeline, key, reuseArtifactPath, artifacts, image, k8s_cpu, runner)
{
    if (reuseArtifactPath && artifacts) {
        stage(key) {
            if (!copyCachedArtifacts("[${key}] Reuse", reuseArtifactPath, artifacts)) {
                reuseArtifactPath = null
            }
        }
        if (reuseArtifactPath) {
            return
        }
    }

    trtllm_utils.launchKubernetesPod(pipeline, createKubernetesPodConfig(image, "build", k8s_cpu, key), "trt-llm", {
        stage(key) {
            stage("[${key}] Run") {
                echoNodeAndGpuInfo(pipeline, key)
                runner()
            }
            stage("Upload") {
                rtServer (
                    id: 'ArtifactoryAws',
                    url: 'https://artifactory.nvidia.com/artifactory',
                    credentialsId: 'aws-artifactory-credentials',
                    // If Jenkins is configured to use an http proxy, you can bypass the proxy when using this Artifactory server:
                    bypassProxy: true,
                    // Configure the connection timeout (in seconds).
                    // The default value (if not configured) is 300 seconds:
                    timeout: 300
                )
                uploadPackagedBuilds(artifacts)
                def cbtsSidecars = cbtsSidecarArtifactsForBuild(artifacts)
                uploadCbtsSidecarArtifacts(cbtsSidecars)
            }
        }
    })
}

def requiresBoltedWheelForArch(cpuArch)
{
    def triples = BOLT_CONSUME_TRIPLES.split(",").collect { it.trim() }.findAll { it }
    return BOLT_CONSUME_ENABLED && (cpuArch in triples || (!triples && (BOLT_PINNED_REF || cpuArch != X86_64_TRIPLE)))
}

def prepareLLMBuild(pipeline, config, versionOverride, wheelVersion = null)
{
    def buildFlags = BUILD_CONFIGS[config]
    def tarName = buildFlags[TARNAME]
    def cpuArch = config.contains("linux_x86_64") ? X86_64_TRIPLE : AARCH64_TRIPLE
    def requiresBoltedArtifact = requiresBoltedWheelForArch(cpuArch)
    def artifacts = [:]
    if (tarName) {
        artifacts[tarName] = tarName
        if (!BOLT_PUBLISH_VARIANT && requiresBoltedArtifact) {
            artifacts["unbolted-${tarName}"] = "unbolted-${tarName}"
        }
        if (buildFlags[CPP_TEST_BUNDLE]) {
            artifacts["cpp-tests-${tarName}"] = "cpp-tests-${tarName}"
        }
    }
    if (buildFlags.containsKey("wheelDirectory") && wheelVersion) {
        def wheelName = "tensorrt_llm-${wheelVersion}-${buildFlags.pythonTag}-${buildFlags.pythonTag}-${buildFlags.platformTag}.whl"
        artifacts["${cpuArch}/${buildFlags.wheelDirectory}${wheelName}"] = requiresBoltedArtifact ? [requireBolt: true] : null
    }
    def runner = {
        artifacts.clear()
        def wheelEnv = !tarName ? ["CMAKE_POLICY_VERSION_MINIMUM=3.5"] : []
        withEnv(wheelEnv) {
            runLLMBuild(pipeline, buildFlags, cpuArch, versionOverride, artifacts)
        }
    }

    return [artifacts, runner]
}

// Returns the id of the BUILD_RETRY_QUERY_IDS signature the failed build attempt
// matched in its step log, or null if it should not be retried. User aborts never
// reach here (runLLMBuild rethrows InterruptedException first).
def matchRetryableBuildFailure(pipeline, Throwable e)
{
    def queries = FailureClassifier.failureEvidenceQueries(InfraFailure.K8S).findAll { it.id in BUILD_RETRY_QUERY_IDS }
    def evidence = FailureEvidenceCollector.collectOriginatingStepEvidence(pipeline, e, queries)
    def classified = FailureClassifier.classify(e, InfraFailure.K8S, evidence)
    return classified instanceof InfraFailure ? evidence?.matchedQueryId : null
}

// Checks LLM_REPO out at env.gitlabCommit into LLM_ROOT, LFS content included. The
// LFS objects are about ten thousand small files, mostly cubin archives, so the
// pull is bound by per-request latency rather than bandwidth and gains from more
// transfers in flight than git-lfs's default 8. GitSCM runs git-lfs in the jnlp
// container, so the setting goes there.
def checkoutSourceWithLfs()
{
    container("jnlp") {
        sh "git config --global lfs.concurrenttransfers 32"
    }
    trtllm_utils.checkoutSource(LLM_REPO, env.gitlabCommit, LLM_ROOT, true, true)
}

def runLLMBuild(pipeline, buildFlags, cpuArch, versionOverride, artifacts)
{
    def tarName = buildFlags[TARNAME]
    def is_linux_x86_64 = cpuArch == X86_64_TRIPLE
    def publishWheel = buildFlags.containsKey("wheelDirectory")
    // Published-wheel jobs use the build image's BASH_ENV for toolchain paths.
    def shellHeader = publishWheel ? "#!/bin/bash\n" : ""
    // Step 1: cloning tekit source code
    sh "pwd && ls -alh"
    sh "env | sort"
    sh "ccache -sv"
    sh "rm -rf **/*.xml *.tar.gz cbts_native_build_graph_*.json.gz"

    checkoutSourceWithLfs()
    // Set the version before copying the source, so the packaged source gets every version record.
    if (versionOverride) {
        withEnv(["TRTLLM_VERSION_OVERRIDE=${versionOverride}"]) {
            sh "${shellHeader}cd ${LLM_ROOT} && python3 scripts/bump_version.py \"\${TRTLLM_VERSION_OVERRIDE}\""
        }
    }

    if (tarName) {
        sh "mkdir TensorRT-LLM"
        sh "cp -r ${LLM_ROOT}/ TensorRT-LLM/src/"
        // The LFS object store repeats content the working tree already holds, and
        // nothing that unpacks the tarball runs git-lfs, so leave it out.
        sh "rm -rf TensorRT-LLM/src/.git/lfs"
    }

    // Step 2: building wheels in container
    // Random sleep to avoid resource contention
    sleep(10 * Math.random())
    sh "curl ifconfig.me || true"
    sh "nproc && free -g && hostname"
    sh "cat ${CCACHE_DIR}/ccache.conf"

    sh "env | sort"
    sh "ldconfig --print-cache || true"
    sh "ls -lh /"
    sh "id || true"
    sh "whoami || true"
    echo "Building TensorRT-LLM Python package ..."
    sh "git config --global --add safe.directory \"*\""
    def pipArgs = is_linux_x86_64 ? "" : "--no-cache-dir"
    if (buildFlags.reinstallDependencies) {
        sh "${shellHeader}pip3 uninstall -y torch"
        sh "${shellHeader}yum remove -y libcudnn*"
    }

    // install python package
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "${shellHeader}cd ${LLM_ROOT} && pip3 install -r requirements-dev.txt ${pipArgs}")

    int buildJobs = (buildFlags[BUILD_JOBS_FOR_CONFIG] ?: BUILD_JOBS) as int
    def cppTestArgs = buildFlags[CPP_TEST_BUNDLE] ? "--extra-cmake-vars TRTLLM_BUILD_CPP_TEST_BUNDLE=ON --extra-make-targets google-tests" : ""
    def wheelArchs = is_linux_x86_64 ? X86_64_WHEEL_ARCHS : AARCH64_WHEEL_ARCHS
    def platformArgs = publishWheel ? " --plat-name ${buildFlags.platformTag}" : ""

    def wheelBuildEnv = ["TRTLLM_BUILD_SOURCE_COMMIT=${env.gitlabCommit}"]
    if (STORED_WHEEL_ENABLED && !publishWheel) {
        wheelBuildEnv += "EXTRA_WHEEL_BUILD_ARGS=--config-setting=--build-option=--compression=stored"
    }
    withEnv(wheelBuildEnv) {
        int buildRetries = 0
        while (true) {
            try {
                // cmake will download third-party sources, so we add retry.
                trtllm_utils.llmExecStepWithRetry(
                    pipeline,
                    script: "${shellHeader}${SKIP_CHILD_SHELL_INIT} && cd ${LLM_ROOT} && python3 scripts/build_wheel.py --clean --use_ccache -G Ninja -j ${buildJobs} -a '${wheelArchs}' --extra-cmake-vars WARNING_IS_ERROR=ON --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON ${buildFlags[WHEEL_EXTRA_ARGS]}${platformArgs} ${cppTestArgs}"
                )
                break
            } catch (InterruptedException e) {
                // User abort / pipeline timeout (FlowInterruptedException): never retry.
                throw e
            } catch (Exception e) {
                def retryReason = null
                if (buildRetries >= BUILD_RETRY_MAX_RETRIES ||
                    buildJobs <= BUILD_RETRY_MIN_JOBS ||
                    (retryReason = matchRetryableBuildFailure(pipeline, e)) == null) {
                    throw e
                }
                buildRetries++
                int newJobs = Math.max(BUILD_RETRY_MIN_JOBS, (int) (buildJobs / 2))
                echo "Wheel build failed (${retryReason}); retrying with -j ${newJobs} (was ${buildJobs}), retry ${buildRetries}/${BUILD_RETRY_MAX_RETRIES}."
                buildJobs = newJobs
            }
        }
    }

    // Check configured product and test sources, applying exclusions and shared diagnostics.
    // The advisory check does not fail the build.
    // Running directly avoids pre-commit hook downloads.
    if (buildFlags.typeCheck) {
        echo "-- Running advisory Pyrefly full-project type check with exclusions..."
        trtllm_utils.llmExecStepWithRetry(
            pipeline,
            script: "cd ${LLM_ROOT} && bash scripts/run_pyrefly.sh --full-project",
            shortCommondRunTimeMax: 240  // always retry on failure if the cmd runs less than 240s
        )
    }

    def wheelName = null
    def wheelPath = null
    if (publishWheel) {
        def wheelNames = findFiles(glob: "${LLM_ROOT}/build/tensorrt_llm-*.whl").collect { it.name }
        if (wheelNames.size() != 1) {
            error("Expected one built wheel in ${LLM_ROOT}/build, found ${wheelNames}.")
        }
        wheelName = wheelNames[0]
        wheelPath = "${LLM_ROOT}/build/${wheelName}"
    }

    if (tarName) {
        // Step 3: packaging wheels into tarfile
        sh "cp ${LLM_ROOT}/build/tensorrt_llm-*.whl TensorRT-LLM/"

        if (buildFlags[CPP_TEST_BUNDLE]) {
            def cppTestTarName = "cpp-tests-${tarName}"
            sh "cmake --install ${LLM_ROOT}/cpp/build --component cpp_test_bundle --prefix '${pwd()}/cpp-test-bundle/cpp/build'"
            sh "tar --use-compress-program='pigz -k' -cf '${cppTestTarName}' -C cpp-test-bundle cpp"
            artifacts[cppTestTarName] = cppTestTarName
        }

        // Precompile optional, relocatable host/Python/Torch ABI-matched CBTS runtime probes (<1s) into
        // the canonical test tarball (the standalone `.whl` was already copied above and stays untouched)
        // so both compiler-less test workers (e.g. GB300 / Slurm) and Post-Merge runs that reuse a
        // cached GenPostMergeBuilds / PR donor tarball always carry ABI-matched probes.
        def cbtsGraphArch = cbtsGraphArchForTar(tarName)
        if (cbtsGraphArch) {
            sh """
                PYTHONPATH='${LLM_ROOT}/jenkins/scripts/cbts' python3 -m cbts.coverage.collection.native_runtime \\
                    --prebuild TensorRT-LLM/attribution/cbts_native || echo "CBTS probe prebuild skipped (non-fatal)"
            """
        }

        // Post-Merge CBTS native build-graph extraction on canonical x86_64 and SBSA builds
        // (excludes SingleDevice and LLVM variants; written outside TensorRT-LLM/ so it stays out of
        // the wheel tarball and is uploaded separately in the Upload stage; non-fatal).
        if (cbtsGraphArch && CBTS_NATIVE_COLLECTION_FLAG) {
            def cbtsGraphOut = "cbts_native_build_graph_${cbtsGraphArch}.json.gz"
            sh """
                rm -f '${cbtsGraphOut}'
                (
                    PYTHONPATH=${LLM_ROOT}/jenkins/scripts/cbts python3 -m cbts.command coverage collection native-build-graph --build-dir ${LLM_ROOT}/cpp/build --repo-root ${LLM_ROOT} --prepare-query &&
                    cmake ${LLM_ROOT}/cpp/build &&
                    PYTHONPATH=${LLM_ROOT}/jenkins/scripts/cbts python3 -m cbts.command coverage collection native-build-graph --build-dir ${LLM_ROOT}/cpp/build --repo-root ${LLM_ROOT} --host-arch ${cbtsGraphArch} --commit '${env.gitlabCommit ?: ""}' --out '${cbtsGraphOut}'
                ) || { rc=\$?; rm -f '${cbtsGraphOut}'; if [ "\$rc" -eq 130 ] || [ "\$rc" -eq 143 ]; then exit "\$rc"; fi; echo "WARNING: CBTS native-build-graph (${cbtsGraphArch}) extraction skipped (rc=\$rc, non-fatal)"; }
            """
        }

        // Step 4: packaging attribution files into tarfile when they exist
        sh "mkdir -p TensorRT-LLM/attribution"
        sh "cp ${LLM_ROOT}/cpp/build/attribution/missing_files.json TensorRT-LLM/attribution/ || true"
        sh "cp ${LLM_ROOT}/cpp/build/attribution/import_payload.json TensorRT-LLM/attribution/ || true"
        sh "cp ${LLM_ROOT}/cpp/build/attribution/file_mappings.json TensorRT-LLM/attribution/ || true"

        sh "mkdir -p TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
        sh "cp -r ${LLM_ROOT}/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/cuda_ptx TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
        sh "cp -r ${LLM_ROOT}/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/cutlass TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
        sh "cp -r ${LLM_ROOT}/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/trtllm TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
        sh "cp -r ${LLM_ROOT}/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/cuda TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
        sh "cp ${LLM_ROOT}/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/KernelParams.h TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
        sh "cp ${LLM_ROOT}/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/KernelParamsDecl.h TensorRT-LLM/cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha/"

        sh "rm -rf ${tarName}"
        sh "pigz --version || true"
        sh "bash -c 'tar --use-compress-program=\"pigz -k\" -cf ${tarName} TensorRT-LLM/'"
        artifacts[tarName] = tarName
    }

    // BOLT consume (premerge): opt-in via BOLT_CONSUME_ENABLED. Pull the branch's
    // latest postmerge-promoted profile bundle and re-BOLT the just-packed
    // tarball IN PLACE, so the artifact that gets uploaded (and every downstream
    // test) exercises the bolted binaries. No-op unless the caller opted in, so
    // normal builds are unaffected. STRICT by design: apply_latest.sh exits
    // non-zero on any failure (missing bundle / apply error) and we do NOT catch
    // it -- a build that asked to consume BOLT profiles fails loudly rather than
    // silently shipping an un-BOLTed tarball that tests would wrongly bless. The
    // parent restricts who may opt in (premerge only, main only); see
    // resolveBoltConsume in L0_MergeRequest.groovy.
    def optimizedWheel = tarName && publishWheel ? "${LLM_ROOT}/build/dlfw/${wheelName}" : null
    def boltApplied = false
    if (BOLT_CONSUME_ENABLED) {
        boltApplied = applyLatestBolt(pipeline, tarName ?: wheelPath, is_linux_x86_64, artifacts, optimizedWheel)
    }
    if (publishWheel && (boltApplied || !requiresBoltedWheelForArch(cpuArch))) {
        def publishedWheel = boltApplied && optimizedWheel ? optimizedWheel : wheelPath
        artifacts["${cpuArch}/${buildFlags.wheelDirectory}${wheelName}"] = [
            path: publishedWheel,
            flat: true,
            props: "bolt.applied=${boltApplied}" +
                (boltApplied && BOLT_PINNED_REF ? ";bolt.ref=${BOLT_PINNED_REF}" : ""),
        ]
        def wheelBase = wheelName.replace('.whl', '')
        for (f in ["missing_files.json", "import_payload.json", "file_mappings.json"]) {
            def attrFile = "${LLM_ROOT}/cpp/build/attribution/${f}"
            if (fileExists(attrFile)) {
                artifacts["${cpuArch}/${buildFlags.wheelDirectory}attribution/${wheelBase}/${f}"] = [path: attrFile, flat: true]
            }
        }
    } else if (publishWheel) {
        echo "[bolt-consume] withholding unoptimized release wheel ${wheelName}; BOLT profiles are unavailable"
    }
}

// Optimize an artifact before publication. Tarballs retain their canonical and
// variant naming policy; standalone wheels replace their input after success.
def applyLatestBolt(pipeline, artifact, is_linux_x86_64, artifacts=null, String outputWheel=null)
{
    def isWheel = artifact.endsWith(".whl")
    def triple = is_linux_x86_64 ? X86_64_TRIPLE : AARCH64_TRIPLE
    def scopedTriples = BOLT_CONSUME_TRIPLES.split(",").collect { it.trim() }.findAll { it }
    if (scopedTriples && !(triple in scopedTriples)) {
        echo "[bolt-consume] consume is scoped to ${scopedTriples.join(', ')}; " +
             "skipping ${triple} (build stays un-BOLTed)"
        return false
    }

    def boltRef = BOLT_PINNED_REF
    def branches = (boltRef && BOLT_PINNED_BRANCH) ?
        [BOLT_PINNED_BRANCH] :
        [BOLT_PINNED_BRANCH, env.gitlabTargetBranch, env.branch_name, "main"]
            .collect { it?.toString()?.trim() }.findAll { it }.unique()
    def optimizedArtifact = isWheel ? "${artifact}.bolted" : "bolted-${artifact}"
    def outputWheelArg = outputWheel ? ' "$BOLT_OUTPUT_WHEEL"' : ""
    def requiresBoltedWheel = (isWheel || outputWheel) && requiresBoltedWheelForArch(triple)
    def applied = false
    stage(isWheel ? "BOLT release wheel" : "BOLT consume") {
        def rc = 3
        def appliedBranch = null
        def netrcPath = "${pwd(tmp: true)}/artifactory-netrc-${UUID.randomUUID()}"
        try {
            trtllm_utils.writeArtifactoryNetrc(netrcPath)
            for (branch in branches) {
                withEnv([
                    "ARTIFACTORY_NETRC=${netrcPath}",
                    "ARTIFACTORY_NETRC_REMOVE_AFTER_READ=1",
                    "ARTIFACTORY_CREDENTIAL_ID=${LLM_ARTIFACTS_LOCATIONS.aws.credential}",
                    "BOLT_PROFILE_REF=${boltRef}",
                    "BOLT_BRANCH=${branch}",
                    "BOLT_TRIPLE=${triple}",
                    "BOLT_INPUT_ARTIFACT=${artifact}",
                    "BOLT_OUTPUT_ARTIFACT=${optimizedArtifact}",
                    "BOLT_OUTPUT_WHEEL=${outputWheel ?: ''}",
                ]) {
                    rc = sh(returnStatus: true, script: """
                        bash ${LLM_ROOT}/scripts/bolt/internal/apply_latest.sh \
                             "\$BOLT_BRANCH" "\$BOLT_TRIPLE" "\$BOLT_INPUT_ARTIFACT" "\$BOLT_OUTPUT_ARTIFACT"${outputWheelArg}
                    """)
                }
                if (rc != 3) {
                    appliedBranch = branch
                    break
                }
                echo "[bolt-consume] no promoted bundle for ${branch}/${triple}"
            }
        } finally {
            sh(label: "Remove Artifactory netrc", script: "rm -f '${netrcPath}'")
        }
        if (rc in [3, 4] && !boltRef && (!requiresBoltedWheel || BOLT_PUBLISH_VARIANT)) {
            def reason = rc == 3 ? "no promoted bundle" : "profile store unreadable"
            echo "[bolt-consume] ${reason} for ${branches.join(', ')}/${triple}; keeping ${artifact} unoptimized"
        } else {
            if (rc == 4) {
                error("[bolt-consume] cannot read the BOLT profile store for ${appliedBranch}/${triple}")
            }
            if (rc == 3) {
                error("[bolt-consume] BOLT bundle ${boltRef ?: 'latest'} not found under " +
                      "${branches.join(', ')}/${triple}; refusing to upload an un-BOLTed artifact")
            }
            if (rc != 0) {
                error("[bolt-consume] apply_latest.sh failed (rc=${rc}) for ${appliedBranch}/${triple}")
            }
            if (isWheel) {
                sh "mv -f '${optimizedArtifact}' '${artifact}'"
            } else if (BOLT_PUBLISH_VARIANT) {
                // Canonical remains unoptimized as BoltProfileGen's input.
                if (artifacts != null) {
                    artifacts[optimizedArtifact] = [
                        path: optimizedArtifact,
                        props: boltRef ? "bolt.ref=${boltRef}" : null,
                    ]
                }
            } else {
                sh """
                    set -e
                    cp -f '${artifact}' 'unbolted-${artifact}'
                    mv -f '${optimizedArtifact}' '${artifact}'
                """
                if (artifacts != null) {
                    artifacts["unbolted-${artifact}"] = "unbolted-${artifact}"
                }
            }
            applied = true
        }
    }
    return applied
}

def buildWheelInContainer(pipeline, libraries=[], triple=X86_64_TRIPLE, clean=false, pre_cxx11abi=false, extra_args="", reconfigure=false)
{
    // Random sleep to avoid resource contention
    sleep(10 * Math.random())
    sh "curl ifconfig.me || true"
    sh "nproc && free -g && hostname"
    sh "ccache -sv"
    sh "cat ${CCACHE_DIR}/ccache.conf"

    // Step 1: cloning tekit source code
    checkoutSourceWithLfs()
    // Step 2: building libs in container
    sh "bash -c 'pip3 show tensorrt || true'"

    if (extra_args == "") {
        extra_args = "-a '${triple == AARCH64_TRIPLE ? AARCH64_WHEEL_ARCHS : X86_64_WHEEL_ARCHS}'"
    }
    if (pre_cxx11abi) {
        extra_args = extra_args + " -l -D 'USE_CXX11_ABI=0'"
    } else {
        if (libraries.size() != 0) {
            extra_args = extra_args + " -l -D 'USE_CXX11_ABI=1'"
        }
    }
    if (clean) {
        extra_args = extra_args + " --clean"
    }
    sh "bash -c 'git config --global --add safe.directory \"*\"'"
    // Because different architectures involve different macros, a comprehensive test is conducted here.
    def buildCommand = "${SKIP_CHILD_SHELL_INIT} && cd ${LLM_ROOT} && python3 scripts/build_wheel.py --use_ccache -G Ninja -j ${BUILD_JOBS} -D 'WARNING_IS_ERROR=ON' ${extra_args}"
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "bash -c \"${buildCommand}\"")
    if (reconfigure) {
        // Verify that reconfiguration works.
        // Configure the built tree again with identical arguments and rebuild it incrementally,
        // so CMake logic that only breaks once the cache and fetched dependencies exist fails CI.
        sh "bash -c \"${buildCommand} --configure_cmake --skip_building_wheel\""
    }
}

def launchStages(pipeline, cpu_arch, enableFailFast, globalVars)
{
    stage("Show Environment") {
        sh "env | sort"
        echo "dockerImage: ${env.dockerImage}"
        echo "gitlabSourceRepoHttpUrl: ${env.gitlabSourceRepoHttpUrl}"
        echo "gitlabCommit: ${env.gitlabCommit}"
        echo "Using GitLab repo: ${LLM_REPO}. Commit: ${env.gitlabCommit}"

        echo "env.globalVars is: ${env.globalVars}"
        globalVars = trtllm_utils.updateMapWithJson(pipeline, globalVars, env.globalVars, "globalVars")
        globalVars = trtllm_utils.initializeCiBudget(pipeline, globalVars, 24, 'HOURS', "Build-${cpu_arch}")
        globalVars[ACTION_INFO] = trtllm_utils.setupPipelineDescription(pipeline, globalVars[ACTION_INFO])
        // BOLT consume flag: source it from globalVars (set by L0_MergeRequest as
        // bolt_consume_build), which is reliably propagated. The standalone
        // boltConsume job parameter is NOT registered on the remote build jobs, so
        // the Parameterized Remote Trigger silently DROPS it -- reading globalVars
        // avoids that per-instance registration dependency. The param/env resolution
        // at the top of the file still applies when set directly on the job.
        if (globalVars[BOLT_CONSUME_BUILD]?.toString() == "true") {
            BOLT_CONSUME_ENABLED = true
            echo "[bolt-consume] enabled via globalVars.bolt_consume_build"
        }
        if (globalVars[BOLT_PROFILE_REF]) {
            BOLT_PINNED_REF = globalVars[BOLT_PROFILE_REF].toString()
            BOLT_PINNED_BRANCH = globalVars[BOLT_PROFILE_BRANCH]?.toString() ?: ""
            echo "[bolt-consume] pinned to profile bundle ${BOLT_PINNED_REF} on ${BOLT_PINNED_BRANCH}"
        }
        // Which architectures consume BOLT, independent of whether a pin resolved.
        if (globalVars[BOLT_CONSUME_TRIPLES_KEY]) {
            BOLT_CONSUME_TRIPLES = globalVars[BOLT_CONSUME_TRIPLES_KEY].toString()
            echo "[bolt-consume] scoped to ${BOLT_CONSUME_TRIPLES}"
        }
        if (globalVars[STORED_WHEEL_BUILD]?.toString() == "true") {
            STORED_WHEEL_ENABLED = true
            echo "Packing the wheel without compression (globalVars.stored_wheel_build)"
        }
        // Same reason as boltConsume directly above: boltPublishVariant is not
        // registered on the remote build jobs, so the Parameterized Remote
        // Trigger drops it and the param resolution at the top of this file
        // leaves it false. Post-merge that is the worst possible default --
        // consume is on (it comes through globalVars and survives), so
        // applyLatestBolt would take the else branch and REPLACE canonical,
        // feeding already-BOLTed binaries to BoltProfileGen, while the test
        // stages fetch a bolted- variant that was never uploaded.
        if (globalVars[BOLT_PUBLISH_VARIANT_KEY]?.toString() == "true") {
            BOLT_PUBLISH_VARIANT = true
            echo "[bolt-consume] publishing bolted- variant via globalVars.bolt_publish_variant"
        }
        CBTS_NATIVE_COLLECTION_FLAG = (globalVars[CBTS_NATIVE_COVERAGE_COLLECTION]?.toString() == "true")
        if (CBTS_NATIVE_COLLECTION_FLAG) {
            echo "[cbts] native build-graph collection enabled via globalVars.cbts_native_coverage_collection"
        }
    }

    def versionOverride = globalVars[TRTLLM_VERSION_OVERRIDE] ?: ""
    def reuseArtifactPath = env.reuseArtifactPath
    // copyCachedArtifacts walks the artifact map as it stands BEFORE the build
    // runs, and bolted-<tarName> is added to that map by applyLatestBolt during
    // the build. So a cache hit would copy canonical only, report success, and
    // leave the test stages fetching a variant that was never published.
    if (reuseArtifactPath && BOLT_PUBLISH_VARIANT) {
        echo "[bolt-consume] ignoring reuseArtifactPath: this run publishes " +
             "bolted- variants, which a cached build has no way to supply"
        reuseArtifactPath = null
    }

    def wheelVersion = null
    if (reuseArtifactPath) {
        wheelVersion = versionOverride.trim()
        if (!wheelVersion) {
            def versionDir = pwd(tmp: true)
            trtllm_utils.checkoutFile(LLM_REPO, env.gitlabCommit, "tensorrt_llm/version.py", versionDir)
            def versionLine = readFile("${versionDir}/version.py").readLines().find { it.startsWith("__version__") }
            def parts = versionLine ? versionLine.split('"') : []
            wheelVersion = parts.size() >= 2 ? parts[1].trim() : ""
            if (!wheelVersion) {
                echo "Could not parse __version__ from tensorrt_llm/version.py; disabling reuseArtifactPath"
                reuseArtifactPath = null
            }
        }
    }

    buildConfigs = [
        "Build TRT-LLM": [LLM_DOCKER_IMAGE] + prepareLLMBuild(
            pipeline,
            cpu_arch == AARCH64_TRIPLE ?
                CONFIG_LINUX_AARCH64 : CONFIG_LINUX_X86_64_VANILLA,
            versionOverride,
            wheelVersion),
        "Build TRT-LLM LLVM": [LLM_DOCKER_IMAGE] + prepareLLMBuild(
            pipeline,
            cpu_arch == AARCH64_TRIPLE ?
                CONFIG_LINUX_AARCH64_LLVM : CONFIG_LINUX_X86_64_LLVM,
            versionOverride,
            wheelVersion),
    ]

    if (cpu_arch == X86_64_TRIPLE) {
        buildConfigs += [
        "Build TRT-LLM SingleDevice": [LLM_DOCKER_IMAGE] + prepareLLMBuild(
            pipeline, CONFIG_LINUX_X86_64_SINGLE_DEVICE, versionOverride, wheelVersion),
        ]
    }

    def wheelConfigs = cpu_arch == X86_64_TRIPLE ?
        [CONFIG_LINUX_X86_64_WHEEL_PY312, CONFIG_LINUX_X86_64_WHEEL_PY314] :
        [CONFIG_LINUX_AARCH64_WHEEL_PY312, CONFIG_LINUX_AARCH64_WHEEL_PY314]
    def imageDefaults = [:]
    for (config in wheelConfigs) {
        def buildFlags = BUILD_CONFIGS[config]
        def image = globalVars[buildFlags.imageKey] ?: (buildFlags.imageParameter ? env[buildFlags.imageParameter] : null)
        if (!image && !imageDefaults) {
            def imageDir = pwd(tmp: true)
            trtllm_utils.checkoutFile(LLM_REPO, env.gitlabCommit, "jenkins/current_image_tags.properties", imageDir)
            imageDefaults = readProperties(file: "${imageDir}/current_image_tags.properties", interpolate: true)
        }
        image = image ?: imageDefaults[buildFlags.imageKey]
        if (!image) {
            error("Missing wheel build image ${buildFlags.imageParameter ? "${buildFlags.imageParameter} / " : ""}${buildFlags.imageKey}")
        }
        buildConfigs["Build Wheel ${buildFlags.pythonTag}"] =
            [image] + prepareLLMBuild(pipeline, config, versionOverride, wheelVersion)
    }

    rtServer (
        id: 'ArtifactoryAws',
        url: 'https://artifactory.nvidia.com/artifactory',
        credentialsId: 'aws-artifactory-credentials',
        // If Jenkins is configured to use an http proxy, you can bypass the proxy when using this Artifactory server:
        bypassProxy: true,
        // Configure the connection timeout (in seconds).
        // The default value (if not configured) is 300 seconds:
        timeout: 300
    )

    def k8s_cpu = "amd64"
    if (cpu_arch == AARCH64_TRIPLE) {
        k8s_cpu = "arm64"
    }

    parallelJobs = buildConfigs.collectEntries{key, values -> [key, {
        script {
            buildOrCache(pipeline, key, reuseArtifactPath, values[1], values[0], k8s_cpu, values[2])
        }
    }]}

    if (cpu_arch == X86_64_TRIPLE && !reuseArtifactPath) {
        def key = "Build With Build Type Debug"
        parallelJobs += [
        (key): {
            script {
                trtllm_utils.launchKubernetesPod(pipeline, createKubernetesPodConfig(LLM_DOCKER_IMAGE, "build-debug", k8s_cpu, key), "trt-llm", {
                    stage(key) {
                        stage("[${key}] Run") {
                            echoNodeAndGpuInfo(pipeline, key)
                            buildWheelInContainer(pipeline, [], X86_64_TRIPLE, false, false,
                                "-a '90' -b Debug --micro_benchmarks -D ENABLE_NANOBIND_PROFILING=ON -D ENABLE_NCCL_PROFILING=ON", true)
                        }
                    }
                })
            }
        }]
    }

    stage("Build") {
        // Infra-scoped fail-fast: a build branch that dies on a positive K8s infra
        // abort is deferred (its siblings keep running) and the job resolves
        // UNSTABLE instead of FAILURE, so L0_MergeRequest.launchJob can skip this
        // arch's tests without cancelling the healthy sibling arch. The shared
        // helper owns the parallel/failFast/UNSTABLE orchestration; the closure
        // supplies the scope policy (build pods are K8s-only today). Gated on
        // ENABLE_INFRA_SCOPED_FAILFAST; off = plain failFast + parallel, as before.
        trtllm_utils.runBranchesWithInfraDefer(pipeline, parallelJobs, enableFailFast,
                ENABLE_INFRA_SCOPED_FAILFAST) { e, stageName ->
            def evidence = FailureEvidenceCollector.collectOriginatingStepEvidence(pipeline, e, FailureClassifier.failureEvidenceQueries(InfraFailure.K8S))
            FailureClassifier.isDeferrableInfra(e, InfraFailure.K8S, evidence)
        }
    } // Build stage
}

pipeline {
    agent {
        kubernetes createKubernetesPodConfig(AGENT_IMAGE, "package", "amd64")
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
        // force datasets to be offline mode, to prevent CI jobs are downloading HF dataset causing test failures
        HF_DATASETS_OFFLINE=1
    }
    stages {
        stage("Build Job") {
            steps {
                launchStages(this, params.targetArch, params.enableFailFast, globalVars)
            }
        }
    } // stage
} // pipeline
