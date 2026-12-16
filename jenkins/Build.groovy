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

// Default-false gate hoisted from globalVars.cbts_coverage_collection so canonical builds extract
// and reuse native build-graph sidecars only for official post-merge test runs.
@Field
boolean CBTS_COLLECTION_ENABLED = false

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
def WHEEL_ARCHS = "wheelArchs"

@Field
def BUILD_JOBS_FOR_CONFIG = "buildJobsForConfig"

@Field
def CPP_TEST_BUNDLE = "cppTestBundle"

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
def BUILD_CONFIGS = [
  // Vanilla TARNAME is used for packaging in runLLMPackage
  // cmake-vars cannot be empty, so passing (default) multi-device configuration.
  (CONFIG_LINUX_X86_64_VANILLA) : [
    (CPP_TEST_BUNDLE): true,
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars ENABLE_MULTI_DEVICE=1 --extra-cmake-vars WARNING_IS_ERROR=ON --extra-cmake-vars NIXL_ROOT=/opt/nvidia/nvda_nixl --extra-cmake-vars MOONCAKE_ROOT=/usr/local/Mooncake --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON --micro_benchmarks",
    (TARNAME) : "TensorRT-LLM.tar.gz",
    (WHEEL_ARCHS): "80;86;89;90;100;103;107;120",
  ],
  (CONFIG_LINUX_X86_64_SINGLE_DEVICE) : [
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars ENABLE_MULTI_DEVICE=0 --extra-cmake-vars WARNING_IS_ERROR=ON --extra-cmake-vars ENABLE_UCX=0 --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON --micro_benchmarks",
    (TARNAME) : "single-device-TensorRT-LLM.tar.gz",
    (WHEEL_ARCHS): "80;86;89;90;100;103;107;120",
  ],
  (CONFIG_LINUX_X86_64_LLVM) : [
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars ENABLE_MULTI_DEVICE=1 --extra-cmake-vars WARNING_IS_ERROR=ON --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON --micro_benchmarks -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_HOST_COMPILER=clang -DCMAKE_LINKER_TYPE=LLD",
    (TARNAME) : "llvm-TensorRT-LLM.tar.gz",
    (WHEEL_ARCHS): "80;86;89;90;100;103;107;120",
  ],
  (CONFIG_LINUX_AARCH64): [
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars WARNING_IS_ERROR=ON --extra-cmake-vars NIXL_ROOT=/opt/nvidia/nvda_nixl --extra-cmake-vars MOONCAKE_ROOT=/usr/local/Mooncake --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON",
    (TARNAME) : "TensorRT-LLM-GH200.tar.gz",
    (WHEEL_ARCHS): "90;100;103;107;120;121",
    (BUILD_JOBS_FOR_CONFIG): "8", // TODO: Remove after fix the build OOM issue on SBSA
  ],
  (CONFIG_LINUX_AARCH64_LLVM) : [
    (WHEEL_EXTRA_ARGS) : "--extra-cmake-vars WARNING_IS_ERROR=ON --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CUDA_HOST_COMPILER=clang -DCMAKE_LINKER_TYPE=LLD",
    (TARNAME) : "llvm-TensorRT-LLM-GH200.tar.gz",
    (WHEEL_ARCHS): "90;100;103;107;120;121",
    (BUILD_JOBS_FOR_CONFIG): "8", // TODO: Remove after fix the build OOM issue on SBSA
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
def JOB_TYPE = "job_type"
@Field
def CBTS_COVERAGE_COLLECTION = "cbts_coverage_collection"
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
    (JOB_TYPE): null,
    (CBTS_COVERAGE_COLLECTION): false,
]

// TODO: Move common variables to an unified location
BUILD_CORES_REQUEST = "8"
BUILD_CORES_LIMIT = "8"
BUILD_MEMORY_REQUEST = "48Gi"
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
                        memory: ${BUILD_MEMORY_REQUEST}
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
                        cpu: '2'
                        memory: 10Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '2'
                        memory: 10Gi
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
                        cpu: '2'
                        memory: 10Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '2'
                        memory: 10Gi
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
    def url = trtllm_utils.llmArtifactsUrl("aws", legacyPath)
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

// Returns the standalone CBTS build-graph sidecar map for canonical builds when official
// post-merge collection is enabled, keeping the graph out of the main wheel artifacts map.
def cbtsSidecarArtifactsForBuild(Map artifacts)
{
    if (!CBTS_COLLECTION_ENABLED || !artifacts) {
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
                for (artifact in artifacts) {
                    def legacyPath = "${reuseArtifactPath}/${artifact.key}"
                    if (!cachedArtifactExists(legacyPath, netrcPath)) {
                        absent.add(legacyPath)
                    }
                }
                if (absent) {
                    error("Cached artifacts are not on aws: ${absent.join(', ')}")
                }
                for (artifact in artifacts) {
                    def sourcePath = "${sourceRoot}/${artifact.key}"
                    def targetPath = "${targetRoot}/${artifact.key}"
                    echo "Copying cached artifact ${sourcePath} to ${targetPath}"
                    def status = artifactoryRequestStatus(
                        "POST", "${copyApi}/${sourcePath}?to=/${targetPath}", netrcPath)
                    if (!(status ==~ /2\d\d/)) {
                        error(artifactoryFailureMessage("aws", targetPath, status, "deploy"))
                    }
                }
                reused = true
            }
            if (reused) {
                def cbtsSidecars = cbtsSidecarArtifactsForBuild(artifacts)
                for (sidecar in cbtsSidecars) {
                    try {
                        def sidecarLegacyPath = "${reuseArtifactPath}/${sidecar.key}"
                        def sidecarUrl = trtllm_utils.llmArtifactsUrl("aws", sidecarLegacyPath)
                        def headStatus = artifactoryRequestStatus("HEAD", sidecarUrl, netrcPath)
                        if (headStatus == "200") {
                            def sidecarSource = "${sourceRoot}/${sidecar.key}"
                            def sidecarTarget = "${targetRoot}/${sidecar.key}"
                            echo "Copying cached CBTS native build graph ${sidecarSource} to ${sidecarTarget}"
                            def copyStatus = artifactoryRequestStatus(
                                "POST", "${copyApi}/${sidecarSource}?to=/${sidecarTarget}", netrcPath)
                            if (!(copyStatus ==~ /2\d\d/)) {
                                echo "WARNING: Cached CBTS native build graph copy to ${sidecarTarget} answered HTTP ${copyStatus} (non-fatal); reusing cached wheel without graph."
                            }
                        } else if (headStatus == "404") {
                            echo "Cached CBTS native build graph absent at ${sidecarLegacyPath} (HTTP 404); reusing cached wheel without rebuild."
                        } else {
                            echo "WARNING: Cached CBTS native build graph check at ${sidecarLegacyPath} answered HTTP ${headStatus} (non-fatal); reusing cached wheel without graph."
                        }
                    } catch (InterruptedException e) {
                        throw e
                    } catch (Exception e) {
                        echo "WARNING: Cached CBTS native build graph copy skipped (non-fatal): ${e}"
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
        def spec = """{
                    "files": [
                        {
                        "pattern": "${filepath}",
                        "target": "${prefix}/${uploadpath}"${propsField}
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
        uploadArtifacts(
            cbtsSidecarArtifacts,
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
    if (reuseArtifactPath) {
        stage(key) {
            if (!copyCachedArtifacts("[${key}] Reuse", reuseArtifactPath, artifacts)) {
                reuseArtifactPath = null
            }
        }
    }
    if (reuseArtifactPath) {
        return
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
                def cbtsSidecars = cbtsSidecarArtifactsForBuild(artifacts).findAll { _, localPath ->
                    fileExists(localPath.toString())
                }
                if (cbtsSidecars) {
                    uploadCbtsSidecarArtifacts(cbtsSidecars)
                }
            }
        }
    })
}

def prepareLLMBuild(pipeline, config, versionOverride)
{
    def buildFlags = BUILD_CONFIGS[config]
    def tarName = buildFlags[TARNAME]

    def is_linux_x86_64 = config.contains("linux_x86_64")
    // Type checking is a platform-independent static analysis, so run it once,
    // on the x86_64 vanilla build only, rather than in every build config.
    def typeCheck = (config == CONFIG_LINUX_X86_64_VANILLA)
    def artifacts = ["${tarName}": tarName]
    if (buildFlags[CPP_TEST_BUNDLE]) {
        artifacts["cpp-tests-${tarName}"] = "cpp-tests-${tarName}"
    }
    def runner = {
        runLLMBuild(
            pipeline, buildFlags, tarName, is_linux_x86_64, versionOverride, typeCheck, artifacts)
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

def runLLMBuild(
    pipeline, buildFlags, tarName, is_linux_x86_64, versionOverride, typeCheck=false, artifacts=null)
{
    // Step 1: cloning tekit source code
    sh "pwd && ls -alh"
    sh "env | sort"
    sh "ccache -sv"
    sh "rm -rf **/*.xml *.tar.gz cbts_native_build_graph_*.json.gz"

    checkoutSourceWithLfs()
    // Set the version before copying the source, so the packaged source gets every version record.
    if (versionOverride) {
        withEnv(["TRTLLM_VERSION_OVERRIDE=${versionOverride}"]) {
            sh "cd ${LLM_ROOT} && python3 scripts/bump_version.py \"\${TRTLLM_VERSION_OVERRIDE}\""
        }
    }

    sh "mkdir TensorRT-LLM"
    sh "cp -r ${LLM_ROOT}/ TensorRT-LLM/src/"
    // The LFS object store repeats content the working tree already holds, and
    // nothing that unpacks the tarball runs git-lfs, so leave it out.
    sh "rm -rf TensorRT-LLM/src/.git/lfs"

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
    def pipArgs = "--no-cache-dir"
    if (is_linux_x86_64) {
        pipArgs = ""
    }

    // install python package
    trtllm_utils.llmExecStepWithRetry(pipeline, script: "cd ${LLM_ROOT} && pip3 install -r requirements-dev.txt ${pipArgs}")

    int buildJobs = (buildFlags[BUILD_JOBS_FOR_CONFIG] ?: BUILD_JOBS) as int
    def cppTestArgs = buildFlags[CPP_TEST_BUNDLE] ? "--extra-cmake-vars TRTLLM_BUILD_CPP_TEST_BUNDLE=ON --extra-make-targets google-tests" : ""

    def wheelBuildEnv = ["TRTLLM_BUILD_SOURCE_COMMIT=${env.gitlabCommit}"]
    if (STORED_WHEEL_ENABLED) {
        wheelBuildEnv += "EXTRA_WHEEL_BUILD_ARGS=--config-setting=--build-option=--compression=stored"
    }
    withEnv(wheelBuildEnv) {
        int buildRetries = 0
        while (true) {
            try {
                // cmake will download third-party sources, so we add retry.
                trtllm_utils.llmExecStepWithRetry(
                    pipeline,
                    script: "${SKIP_CHILD_SHELL_INIT} && cd ${LLM_ROOT} && python3 scripts/build_wheel.py --clean --use_ccache -G Ninja -j ${buildJobs} -a '${buildFlags[WHEEL_ARCHS]}' ${buildFlags[WHEEL_EXTRA_ARGS]} ${cppTestArgs}"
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
    if (typeCheck) {
        echo "-- Running advisory Pyrefly full-project type check with exclusions..."
        trtllm_utils.llmExecStepWithRetry(
            pipeline,
            script: "cd ${LLM_ROOT} && bash scripts/run_pyrefly.sh --full-project",
            shortCommondRunTimeMax: 240  // always retry on failure if the cmd runs less than 240s
        )
    }

    // Step 3: packaging wheels into tarfile
    sh "cp ${LLM_ROOT}/build/tensorrt_llm-*.whl TensorRT-LLM/"
    if (buildFlags[CPP_TEST_BUNDLE]) {
        def cppTestTarName = "cpp-tests-${tarName}"
        sh "cmake --install ${LLM_ROOT}/cpp/build --component cpp_test_bundle --prefix '${pwd()}/cpp-test-bundle/cpp/build'"
        sh "tar --use-compress-program='pigz -k' -cf '${cppTestTarName}' -C cpp-test-bundle cpp"
    }

    // Step 4: packaging attribution files into tarfile when they exist
    sh "mkdir -p TensorRT-LLM/attribution"
    sh "cp ${LLM_ROOT}/cpp/build/attribution/missing_files.json TensorRT-LLM/attribution/ || true"
    sh "cp ${LLM_ROOT}/cpp/build/attribution/import_payload.json TensorRT-LLM/attribution/ || true"
    sh "cp ${LLM_ROOT}/cpp/build/attribution/file_mappings.json TensorRT-LLM/attribution/ || true"

    // Precompile optional, relocatable host/Python/Torch ABI-matched CBTS runtime probes into the
    // canonical CI tarball so compiler-less test workers (e.g. GB300 / Slurm) can attach both probes.
    def cbtsGraphArch = cbtsGraphArchForTar(tarName)
    if (cbtsGraphArch) {
        sh """
            mkdir -p TensorRT-LLM/attribution/cbts_native
            PYTHONPATH=${LLM_ROOT}/jenkins/scripts/cbts python3 -c 'from cbts.coverage.collection.native_runtime import build_cuda_preload_hook; build_cuda_preload_hook("TensorRT-LLM/attribution/cbts_native/libcbts_cuda_hook.so")' || echo "CBTS libcbts_cuda_hook.so prebuild skipped (non-fatal)"
            PYTHONPATH=${LLM_ROOT}/jenkins/scripts/cbts python3 -c 'from cbts.coverage.collection.native_runtime import build_torch_dispatch_hook; build_torch_dispatch_hook("TensorRT-LLM/attribution/cbts_native/_cbts_torch_dispatch.so")' || echo "CBTS _cbts_torch_dispatch.so prebuild skipped (non-fatal)"
        """
    }

    // Post-Merge CBTS native build-graph extraction on canonical x86_64 and SBSA builds
    // (excludes SingleDevice and LLVM variants; written outside TensorRT-LLM/ so it stays out of
    // the wheel tarball and is uploaded separately in the Upload stage; non-fatal).
    if (cbtsGraphArch && CBTS_COLLECTION_ENABLED) {
        def cbtsGraphOut = "cbts_native_build_graph_${cbtsGraphArch}.json.gz"
        sh """
            rm -f '${cbtsGraphOut}'
            (
                PYTHONPATH=${LLM_ROOT}/jenkins/scripts/cbts python3 -m cbts.command coverage collection native-build-graph --build-dir ${LLM_ROOT}/cpp/build --repo-root ${LLM_ROOT} --prepare-query &&
                cmake ${LLM_ROOT}/cpp/build &&
                PYTHONPATH=${LLM_ROOT}/jenkins/scripts/cbts python3 -m cbts.command coverage collection native-build-graph --build-dir ${LLM_ROOT}/cpp/build --repo-root ${LLM_ROOT} --host-arch ${cbtsGraphArch} --out '${cbtsGraphOut}'
            ) || { rm -f '${cbtsGraphOut}'; echo "CBTS native-build-graph (${cbtsGraphArch}) extraction skipped (non-fatal)"; }
        """
    }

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
    if (BOLT_CONSUME_ENABLED) {
        applyLatestBolt(pipeline, tarName, is_linux_x86_64, artifacts)
    }
}

// Premerge consumption helper: run the OSS engine's apply_latest.sh (pull-latest,
// llvm-bolt staging, apply_bolt) to replace <tarName> with its bolted
// equivalent. Runs inside the build pod after packing.
def applyLatestBolt(pipeline, tarName, is_linux_x86_64, artifacts=null)
{
    // Resolved here rather than passed down, so it must agree with the branch the
    // parent vetted before setting boltConsume. It does today: getCommonParameters
    // forwards neither of these, so a build launched by L0_MergeRequest.groovy lands
    // on "main" -- the only branch with a promoted bundle. Revisit together with the
    // parent's main-only gate if either name starts being forwarded.
    // The pinned branch wins when there is one: the pin names an object under
    // exactly that branch's promote directory, and the expression below is not
    // the one the pin was resolved with, so re-deriving could look in the wrong
    // place and find nothing.
    def branch = BOLT_PINNED_BRANCH ?: (env.gitlabTargetBranch ?: env.branch_name ?: "main")
    def triple = is_linux_x86_64 ? "x86_64-linux-gnu" : "aarch64-linux-gnu"
    // An architecture outside the parent's consume scope has nothing to apply, so
    // stop before asking the profile store for a bundle that is not there. Only
    // aarch64 has a profile producer today, and this job runs for both.
    //
    // The scope is its own fact, not something read off the pin: an unresolvable
    // pin is deliberately non-fatal, so deciding the architecture from the pin
    // meant x86_64 skipped cheaply when the pin resolved and did minutes of
    // pointless work when it did not. Same outcome either way -- there is no
    // x86_64 bundle to apply -- but the cost and the log differed for a reason
    // that has nothing to do with architecture.
    //
    // Empty means unrestricted, so a job run directly keeps today's behaviour of
    // attempting and skipping gracefully.
    def scopedTriples = BOLT_CONSUME_TRIPLES.split(",").collect { it.trim() }.findAll { it }
    if (scopedTriples && !(triple in scopedTriples)) {
        echo "[bolt-consume] consume is scoped to ${scopedTriples.join(', ')}; " +
             "skipping ${triple} (build stays un-BOLTed)"
        return
    }
    // The bundle this pipeline pinned, or "" to take whatever `latest` is now.
    // Exported to apply_latest.sh, which passes it to artifactory.sh; also stamped
    // onto the published artifact so a consumer can verify what it received.
    def boltRef = BOLT_PINNED_REF
    stage("BOLT consume") {
        // apply_latest.sh exit codes: 0 = applied, 2 = apply error, 3 = no promoted
        // bundle for branch/triple, 4 = the profile store could not be read. Capture
        // the code so a MISSING bundle (e.g. x86_64 before an x86 bundle is promoted)
        // is a graceful SKIP rather than a hard build failure, while a real apply
        // error still fails loudly. An unreadable store ends as a missing bundle
        // does, with its reason logged.
        //
        // apply_latest.sh reads the bundle through the read helper, which takes the
        // publishing credential for the aws location from a netrc. The script removes
        // the netrc once it has the bundle and before it applies it
        // (ARTIFACTORY_NETRC_REMOVE_AFTER_READ), so only the read runs while the
        // credential is on the node. The script downloads the LLVM release for
        // llvm-bolt only after the netrc is gone, from GITHUB_MIRROR. The removal
        // below is for a script that ended before removing the netrc.
        def netrcPath = "${pwd(tmp: true)}/artifactory-netrc-${UUID.randomUUID().toString()}"
        def rc = 0
        try {
            trtllm_utils.writeArtifactoryNetrc(netrcPath)
            withEnv([
                "ARTIFACTORY_NETRC=${netrcPath}",
                "ARTIFACTORY_NETRC_REMOVE_AFTER_READ=1",
                "ARTIFACTORY_CREDENTIAL_ID=${LLM_ARTIFACTS_LOCATIONS.aws.credential}",
            ]) {
                rc = sh(returnStatus: true, script: """
                    set -e
                    export BOLT_PROFILE_REF='${boltRef}'
                    bash ${LLM_ROOT}/scripts/bolt/internal/apply_latest.sh \
                         ${branch} ${triple} ${tarName} bolted-${tarName}
                """)
            }
        } finally {
            sh(label: "Remove Artifactory netrc", script: "rm -f '${netrcPath}'")
        }
        def storeUnreadable = (rc == 4)
        if (storeUnreadable) {
            echo "[bolt-consume] the BOLT profile store could not be read for ${branch}/${triple}: the store " +
                 "refused the request or the read failed. The messages above give the cause, and name the " +
                 "credential if it was rejected."
        }
        if ((rc == 3 || storeUnreadable) && boltRef) {
            // Unpinned, rc=3 legitimately means "this branch has nothing promoted"
            // -- true for x86_64, which has no profile producer -- and skipping is
            // right; an unreadable store is skipped the same way. Pinned, neither
            // can pass: the pipeline read this exact ref minutes ago, so a bundle
            // that is absent or cannot be read is a real failure. Skipping would
            // leave bolted-${tarName} unpublished, and the test stages fetch it by
            // name, so an Artifactory blip here would surface as a pile of
            // unexplained 404s in a different job.
            def problem = storeUnreadable ? "could not be read" : "not found"
            error("[bolt-consume] pinned BOLT bundle ${boltRef} ${problem} under ${branch}/${triple}. " +
                  "The pipeline pinned a bundle this build cannot fetch; refusing to silently produce " +
                  "an un-BOLTed build that downstream stages expect to be optimized.")
        }
        if (storeUnreadable) {
            echo "[bolt-consume] no bundle read for ${branch}/${triple}; skipping (build stays un-BOLTed)"
            return
        }
        if (rc == 3) {
            echo "[bolt-consume] no promoted bundle for ${branch}/${triple}; skipping (build stays un-BOLTed)"
            return
        }
        if (rc != 0) {
            error("[bolt-consume] apply_latest.sh failed (rc=${rc}) for ${branch}/${triple}")
        }
        // Applied. Which name the BOLTed build takes depends on who consumes this
        // build, and the two cases are opposites:
        //
        //   pre-merge  -- BOLTed becomes canonical, original kept as unbolted-.
        //                 Every downstream consumer should exercise the optimized
        //                 build, and canonical is what they all fetch.
        //   post-merge -- canonical stays UN-BOLTed and the optimized build is
        //                 published beside it as bolted-<tarName>. Canonical is
        //                 BoltProfileGen's input; replacing it would generate the
        //                 next bundle from already-optimized binaries.
        //
        // Both register the second variant through the caller's artifacts map, so
        // it is pushed by buildOrCache OUTSIDE the build container -- rtUpload here
        // fails with "Couldn't find JFrog Instance ID: Artifactory", the server not
        // being resolvable in the container context. Added only on a successful
        // apply, so a skipped arch never references a nonexistent file.
        if (BOLT_PUBLISH_VARIANT) {
            sh """
                set -e
                echo '[bolt-consume] ${tarName} left un-BOLTed (BoltProfileGen input); optimized build published as bolted-${tarName}'
            """
            if (artifacts != null) {
                // bolt.ref records WHICH bundle produced it, so a consumer can
                // assert it matches the pin rather than trusting the filename, and
                // an A/B job can tell the two sides apart by property rather than
                // by a name that means the opposite thing pre-merge.
                artifacts["bolted-${tarName}"] = [
                    path: "bolted-${tarName}",
                    props: boltRef ? "bolt.ref=${boltRef}" : null,
                ]
            }
        } else {
            sh """
                set -e
                cp -f ${tarName} unbolted-${tarName}
                mv -f bolted-${tarName} ${tarName}
                echo '[bolt-consume] ${tarName} is now BOLTed; original preserved as unbolted-${tarName}'
            """
            if (artifacts != null) {
                artifacts["unbolted-${tarName}"] = "unbolted-${tarName}"
            }
        }
    }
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
        if (triple == AARCH64_TRIPLE) {
            extra_args = "-a '90;100;103;107;120;121'"
        } else {
            extra_args = "-a '80;86;89;90;100;103;107;120'"
        }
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
        CBTS_COLLECTION_ENABLED = (globalVars["cbts_coverage_collection"]?.toString() == "true")
        if (CBTS_COLLECTION_ENABLED) {
            echo "[cbts] native build-graph collection enabled via globalVars.cbts_coverage_collection"
        }
    }

    def versionOverride = globalVars[TRTLLM_VERSION_OVERRIDE] ?: ""
    buildConfigs = [
        "Build TRT-LLM": [LLM_DOCKER_IMAGE] + prepareLLMBuild(
            pipeline,
            cpu_arch == AARCH64_TRIPLE ?
                CONFIG_LINUX_AARCH64 : CONFIG_LINUX_X86_64_VANILLA,
            versionOverride),
        "Build TRT-LLM LLVM": [LLM_DOCKER_IMAGE] + prepareLLMBuild(
            pipeline,
            cpu_arch == AARCH64_TRIPLE ?
                CONFIG_LINUX_AARCH64_LLVM : CONFIG_LINUX_X86_64_LLVM,
            versionOverride),
    ]

    if (cpu_arch == X86_64_TRIPLE) {
        buildConfigs += [
        "Build TRT-LLM SingleDevice": [LLM_DOCKER_IMAGE] + prepareLLMBuild(
            pipeline, CONFIG_LINUX_X86_64_SINGLE_DEVICE, versionOverride),
        ]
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
    def reuseArtifactPath = env.reuseArtifactPath
    // copyCachedArtifacts walks the artifact map as it stands BEFORE the build
    // runs, and bolted-<tarName> is added to that map by applyLatestBolt during
    // the build. So a cache hit would copy canonical only, report success, and
    // leave the test stages fetching a variant that was never published.
    //
    // Pre-declaring the variant in the map instead would break the builds where
    // it is legitimately absent (x86_64 is outside the consume scope), so the
    // reuse is dropped rather than taught about an artifact it cannot predict.
    // reuse_build is a manual `/bot run` opt-in, never a default, and asking to
    // skip the build on a run whose purpose is to produce these binaries is
    // already contradictory.
    if (reuseArtifactPath && BOLT_PUBLISH_VARIANT) {
        echo "[bolt-consume] ignoring reuseArtifactPath: this run publishes " +
             "bolted- variants, which a cached build has no way to supply"
        reuseArtifactPath = null
    }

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
                trtllm_utils.launchKubernetesPod(pipeline, createKubernetesPodConfig(LLM_DOCKER_IMAGE, "build", k8s_cpu, key), "trt-llm", {
                    stage(key) {
                        stage("[${key}] Run") {
                            echoNodeAndGpuInfo(pipeline, key)
                            buildWheelInContainer(pipeline, [], X86_64_TRIPLE, false, false, "-a '90' -b Debug --micro_benchmarks", true)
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
        GITHUB_MIRROR="https://urm.nvidia.com/artifactory/github-go-remote"
        PIP_INDEX_URL="https://artifactory.pdx.nvidia.com/artifactory/api/pypi/pypi-remote/simple"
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
