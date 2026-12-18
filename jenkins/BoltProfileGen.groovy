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

// =============================================================================
// BoltProfileGen.groovy - helper job: BOLT profile generation.
//
// Pulls the BOLT-compatible tarball produced by Build.groovy, then fans
// out one perf-sanity run per workload: each drives the perf harness
// (jenkins/scripts/perf/local/run_disagg.sh) for an existing test id, with the
// generic POST_INSTALL_HOOK (scripts/bolt/internal/perf_instrument_hook.sh)
// swapping in BOLT-instrumented libs so the run emits .fdata. A single merge job
// (scripts/bolt/internal/slurm_merge.sh) gathers every workload's .fdata, merges
// + packages the promotable bundle.
//
// Launched from the postmerge pipeline's SBSA branch with promote=true, so it
// runs on that pipeline's cadence; also runnable on demand with explicit params.
// APPLY_PROFILES (default on) re-BOLTs that tarball in the same run
// ("consume immediately after generating"); PROMOTE (set by the postmerge launch,
// opt-in elsewhere) publishes the packaged bundle to the branch-keyed Artifactory
// path so premerge can pull `latest` (apply_latest.sh).
// =============================================================================

import groovy.transform.Field
import com.nvidia.bloom.CloudManager
import com.nvidia.bloom.SlurmConfig
import com.nvidia.bloom.SlurmCluster
import com.nvidia.bloom.SlurmPartition
import com.nvidia.bloom.Utils

// LLM repository configuration
withCredentials([string(credentialsId: 'default-llm-repo', variable: 'DEFAULT_LLM_REPO')]) {
    LLM_REPO = env.gitlabSourceRepoHttpUrl ? env.gitlabSourceRepoHttpUrl : "${DEFAULT_LLM_REPO}"
}
LLM_ROOT = "llm"

// Input tarball location (passed from the parent via artifactPath, same as
// Build/L0_Test).
ARTIFACT_PATH = env.artifactPath ? env.artifactPath : "sw-tensorrt-generic/llm-artifacts/${JOB_NAME}/${BUILD_NUMBER}"

// Build artifacts (build_info.txt, packaged builds, waive_list/) are published to the
// primary location and read from it first; LLM_ARTIFACTS_PRIMARY ("aws", the default, or "urm")
// selects it. Reads fall back to the other location only when a file is absent.
// The shared library holds the locations' settings: credential is the identity that publishes
// to the location; reads from aws use it too.
LLM_ARTIFACTS_LOCATIONS = trtllm_utils.llmArtifactsLocations()

// Exit code of jenkins/scripts/fetch_build_artifact.sh that this pipeline acts on, by the name
// the helper gives it. tests/unittest/scripts/test_fetch_build_artifact.py checks that it
// matches.
FETCH_ABSENT = 2

// The primary location a parent pipeline passed in globalVars, which this job uses instead of its
// own controller's LLM_ARTIFACTS_PRIMARY. Empty when the job was started on its own.
LLM_ARTIFACTS_PRIMARY_KEY = "llm_artifacts_primary"
LLM_ARTIFACTS_PRIMARY_FROM_PARENT = ""

def llmArtifactsPrimary()
{
    def primary = LLM_ARTIFACTS_PRIMARY_FROM_PARENT ?: env.LLM_ARTIFACTS_PRIMARY ?: "aws"
    if (!(primary in ["aws", "urm"])) {
        error("LLM_ARTIFACTS_PRIMARY must be 'aws' or 'urm', not '${primary}'")
    }
    return primary
}

X86_64_TRIPLE = "x86_64-linux-gnu"
AARCH64_TRIPLE = "aarch64-linux-gnu"

LLM_DOCKER_IMAGE = env.dockerImage
AGENT_IMAGE = env.dockerImage ? env.dockerImage.replace("aarch64", "x86_64") : env.dockerImage
// Registry host of the CI images
ARTIFACTORY_DOCKER_HOST = "artifactory.nvidia.com"
// Read-only artifactory pull credentials
ARTIFACTORY_CREDENTIALS_ID = "trtllm-artifactory-credentials"

// ---- bolt-specific params ---------------------------------------------------
// Declared in the parameters{} block below and/or passed by launchJob; each
// resolves as `params.X ?: env.X ?: default`, so empty keeps the default here.
// targetArch        : aarch64-linux-gnu | x86_64-linux-gnu
// boltRef           : source ref/commit the tarball was built from
// branch            : branch name for the branch-keyed promote path
// slurmPlatform     : SlurmConfig platform string (GPU + multi-node for sbsa)
// boltTarName       : TARNAME to profile (e.g. TensorRT-LLM-GH200.tar.gz)
// promote           : "true" to publish the bundle to the branch `latest` path
// applyProfiles     : "true" to re-BOLT the tarball in the same run
TARGET_ARCH   = params.targetArch   ?: env.targetArch ?: AARCH64_TRIPLE
BOLT_REF      = params.boltRef      ?: (env.artifactCommit ?: env.gitlabCommit ?: "unknown")
BRANCH        = params.branch       ?: (env.gitlabTargetBranch ?: "main")
// SBSA multi-node: flexible node count (sbatch sets --nodes itself).
// Default aarch64 platform: gb300-flex-oci-jhb. Override via params.slurmPlatform
// for a different cluster; the parent postmerge launch does not pass
// slurmPlatform, so this default governs every run.
SLURM_PLATFORM= params.slurmPlatform?: (TARGET_ARCH == AARCH64_TRIPLE ? "gb300-flex-oci-jhb" : "")
BOLT_TARNAME  = params.boltTarName  ?: (TARGET_ARCH == AARCH64_TRIPLE ? "TensorRT-LLM-GH200.tar.gz" : "TensorRT-LLM.tar.gz")
NUM_NODES     = params.numNodes     ?: "2"   // legacy single-workload wiring (unused by fan-out)
// promote: publish the packaged bundle to the branch-keyed Artifactory path as
// both a versioned copy and latest.tar.gz. Default OFF (opt-in): the postmerge
// trigger sets promote=true; the premerge "generate + consume without
// promoting" override leaves it false. See promoteBundle().
PROMOTE       = (params.promote ?: "false").toString()
// applyProfiles: after merge, re-BOLT the input tarball with the just-generated
// bundle -> bolted tarball on the cluster ("consume immediately after generating").
// The merge job (slurm_merge.sh) runs apply_bolt.py when BOLT_APPLY=1.
APPLY_PROFILES = (params.applyProfiles ?: "true").toString()
// publishBoltedCanonical: after merge (and, if applicable, promote), push the
// just-BOLTed tarball back to the input artifactPath under the CANONICAL name so
// downstream consumers of that build get BOLT transparently, preserving the
// original as unbolted-<tarball>. Requires APPLY_PROFILES=true (the bolted tarball
// is produced by the merge job's BOLT_APPLY=1 step) and PROMOTE=true (only the
// postmerge producer repushes a canonical). Default OFF -- the rollout is flipped
// on in a follow-up change -- so this is inert until then. Resolution mirrors the
// other toggles: param, then env.
PUBLISH_BOLTED_CANONICAL = (params.boltPublishCanonical ?: env.boltPublishCanonical ?: "false").toString() == "true"
// Multiply each workload's client `iterations` (num_requests = concurrency *
// iterations) to lengthen the measured serving window without editing the shared
// perf-sanity configs. Default 64: the point where the aggregated workloads'
// steady-state function set converges. Disagg wants its own value, so this should
// split into per-mode knobs once those workloads are re-enabled. Consumed by
// tests/integration/defs/perf/test_perf_sanity.py via EXTRA_CONTAINER_EXPORTS.
BOLT_ITER_MULT = (params.boltIterMult ?: env.boltIterMult ?: "64").toString()

TRIPLE = TARGET_ARCH

// SLURM states in which the job is still alive, i.e. no terminal verdict yet.
// COMPLETING (CG) is the one that bites: the tasks have exited but slurmctld is
// still running the epilog and reclaiming nodes, which on a large allocation
// outlasts the poll interval below. ExitCode is not final in that window either
// (accounting lags the state transition), so waiting for a genuinely terminal
// state is what makes the 0:0 check meaningful.
// Keep in sync with SLURM_NON_TERMINAL_STATES in jenkins/L0_Test.groovy.
SLURM_NON_TERMINAL_STATES = [
    "RUNNING", "PENDING", "CONFIGURING", "COMPLETING",
    "REQUEUED", "RESIZING", "SUSPENDED", "SIGNALING", "STOPPED",
]

// Fan-out workload set. Each entry is an EXISTING perf-sanity test id (the
// cluster-tuned config lives in tests/scripts/perf-sanity/{aggregated,
// disaggregated}/); the perf harness (jenkins/scripts/perf) runs it, and the
// generic POST_INSTALL_HOOK (scripts/bolt/internal/perf_instrument_hook.sh)
// swaps in BOLT-instrumented libs so the run emits .fdata. submit.py derives
// runtime mode + SLURM node count from the test id / config, so we don't size
// allocations here.
//   name   : short BOLT label -> $FDATA_ROOT/<name>/<host> and manifest workload
//   testId : pytest node id: perf/test_perf_sanity.py::test_e2e[<case>]
// NOTE: entries mirror perf-sanity test-db cases and must be kept in sync with
// them. The 3 GB200 agg entries are the validated set; disagg is the follow-on scope.
BOLT_WORKLOADS = [
    [name: "dsr1_agg_1k1k_c2",     testId: "perf/test_perf_sanity.py::test_e2e[aggr-deepseek_r1_fp4_v2_grace_blackwell-r1_fp4_v2_tp4_mtp3_1k1k]"],
    [name: "dsr1_agg_8k1k_c2",     testId: "perf/test_perf_sanity.py::test_e2e[aggr-deepseek_r1_fp4_v2_grace_blackwell-r1_fp4_v2_tp4_mtp3_8k1k]"],
    // re-enable after TRTLLMINF-443
    //[name: "dsr1_agg_1k1k_c1024",  testId: "perf/test_perf_sanity.py::test_e2e[aggr-deepseek_r1_fp4_v2_grace_blackwell-r1_fp4_v2_dep4_mtp1_1k1k]"],
    // --- disagg (multi-node): OUT OF SCOPE for this PR, left commented out.
    //     Disagg gen-worker bring-up under BOLT instrumentation is still flaky
    //     (servers hang / a gen worker crashes at startup), and the fan-out is
    //     all-or-nothing today: pollSlurm hard-fails on any non-COMPLETED job
    //     and Merge+Package runs only after every parallel branch succeeds, so
    //     one occurrence of that hang throws away the GPU-hours of every
    //     workload that DID finish and produces no bundle. Re-enable together
    //     with per-workload best-effort collection (merge over whatever .fdata
    //     landed, failing only if the validated agg set is missing).
    // [name: "dsr1_disagg_128k8k_c1",  testId: "perf/test_perf_sanity.py::test_e2e[disagg-e2e-gb200_deepseek-r1-fp4_128k8k_con1_ctx1_pp8_gen1_tep8_eplb0_mtp3_ccb-NIXL]"],
    // [name: "k2_disagg_1k1k_c4",      testId: "perf/test_perf_sanity.py::test_e2e[disagg-e2e-gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL]"],
    // [name: "dsr1_disagg_1k1k_c1",    testId: "perf/test_perf_sanity.py::test_e2e[disagg-e2e-gb200_deepseek-r1-fp4_1k1k_con1_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL]"],
    // [name: "dsr1_disagg_128k8k_c128",testId: "perf/test_perf_sanity.py::test_e2e[disagg-e2e-gb200_deepseek-r1-fp4_128k8k_con128_ctx1_pp8_gen1_dep16_eplb0_mtp1_ccb-NIXL]"],
    // [name: "dsv32_disagg_32k4k_c1",  testId: "perf/test_perf_sanity.py::test_e2e[disagg-e2e-gb200_deepseek-v32-fp4_32k4k_con1_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL]"],
]

// Lightweight CPU dispatcher pod: it only SSHes to the SLURM frontend and polls
// sacct; the heavy work runs on the cluster. Mirrors the "agent" pod type in
// L0_MergeRequest.groovy::createKubernetesPodConfig (cloud, nodeSelector,
// nodeAffinity, resources, PVC), with an `alpine` work container so BSL's
// withSlurmSshCredentials can apk-install ssh as root (the devel image can't).
def createKubernetesPodConfig(image, arch = "amd64")
{
    // amd64 is hardcoded: the jnlp + alpine images are arch-specific, so the pod
    // must land on an amd64 node (the aarch64/SBSA work runs on the SLURM cluster,
    // not on this pod). The `arch` arg is intentionally ignored.
    def jnlpImage = "artifactory.pdx.nvidia.com/sw-ipp-blossom-sre-docker-local/lambda/custom_jnlp_images_amd_linux:jdk17"
    def selectors = """
                  nvidia.com/node_type: builder
                  kubernetes.io/arch: amd64
                  kubernetes.io/os: linux"""
    def containerConfig = """
                  - name: alpine
                    image: artifactory.pdx.nvidia.com/docker-remote/alpine:latest
                    command: ['cat']
                    tty: true
                    resources:
                      requests:
                        cpu: '2'
                        memory: 5Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '2'
                        memory: 5Gi
                        ephemeral-storage: 25Gi
                    imagePullPolicy: Always"""
    def nodeLabel = trtllm_utils.generateNodeLabel("cpu")
    def podConfig = [
        cloud: "kubernetes-cpu",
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
                        memory: 5Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '2'
                        memory: 5Gi
                        ephemeral-storage: 25Gi
                volumes:
                - name: sw-tensorrt-pvc
                  persistentVolumeClaim:
                    claimName: sw-tensorrt-pvc
        """.stripIndent(),
    ]
    return podConfig
}


// Run a bash script on a remote login node whose shell may be csh/tcsh.
// Utils.bashWrappedRemoteCmd escapes with POSIX `'\''`, which the REMOTE login
// shell must parse -- fine on bash logins (oci-hsg) but csh/tcsh (aws-dfw)
// chokes ("Unmatched '", "set: Variable name must begin with a letter", "fi:
// Command not found"). Base64 the script instead: the payload is [A-Za-z0-9+/=]
// only, so it survives ANY login shell verbatim, and `base64 -d | bash` runs it
// under bash. Returns a value shaped for sshUserCmd's remotecmd arg (double
// quoted, like the plain mkdir/tar calls).
def b64BashRemoteCmd(String script)
{
    String b64 = script.bytes.encodeBase64().toString()
    return "\"echo ${b64} | base64 -d | bash\""
}

// As above, but for scripts that read their OWN stdin. `base64 -d | bash` makes
// bash read the script FROM stdin, so any `cat`/`read` inside it would swallow
// the rest of its own source instead of the caller's pipe. Decode to a file and
// run that, leaving stdin connected to whatever ssh forwarded. scriptPath is
// Groovy-interpolated (never a shell variable) so nothing here needs `$`, which
// would otherwise be eaten by the local shell building the ssh command.
def b64BashRemoteCmdStdin(String script, String scriptPath)
{
    String b64 = script.bytes.encodeBase64().toString()
    return "\"echo ${b64} | base64 -d > ${scriptPath}; trap 'rm -f ${scriptPath}' EXIT; bash ${scriptPath}\""
}

// For scripts too long for the two above, such as those carrying fetch_verified:
// a csh/tcsh login shell rejects a word that long ("Word too long"). Copies the
// script to the cluster as a file and returns the sshUserCmd remotecmd that runs it
// under bash, with stdin left connected to whatever ssh forwards. The script must
// hold no secret: it stays at remotePath, so a retried step can run it again.
def bashRemoteScriptFile(pipeline, remote, String script, String localPath, String remotePath)
{
    pipeline.writeFile(file: localPath, text: script)
    Utils.copyFileToRemoteHost(pipeline, remote, localPath, remotePath)
    return "\"bash ${remotePath}\""
}

// An image address in the enroot URI form that pyxis takes, <host>#<path>. This is the
// conversion L0_Test.groovy makes for its SLURM jobs. An address already in that form
// is returned as it is.
def enrootImage(String image)
{
    return (image ?: "").replace("${ARTIFACTORY_DOCKER_HOST}/", "${ARTIFACTORY_DOCKER_HOST}#")
}

// Gives the collect and merge jobs of one run their sign-in to the image registry,
// which refuses anonymous pulls. enroot takes the sign-in from
// $ENROOT_CONFIG_PATH/.credentials, so the run gets a directory of its own for it,
// as the SLURM jobs of L0_Test.groovy do, and not the account's ~/.config/enroot,
// which every job of the account shares. The entry reaches the cluster as the netrc
// of the tarball download does: rendered from shell variables on the agent and fed
// over ssh stdin, never part of a script's text.
def writeEnrootCredentials(pipeline, remote, String configDir, String localScriptDir,
                           String remoteScriptDir)
{
    def write = """
        set -e
        umask 077
        mkdir -p ${configDir}
        # The modes must also hold for a path that an earlier build left behind.
        chmod 700 ${configDir}
        rm -f ${configDir}/.credentials
        cat > ${configDir}/.credentials
    """.stripIndent()
    def runWrite = bashRemoteScriptFile(pipeline, remote, write,
        "${localScriptDir}/write_enroot_credentials.sh", "${remoteScriptDir}/write_enroot_credentials.sh")
    pipeline.withCredentials([pipeline.usernamePassword(credentialsId: ARTIFACTORY_CREDENTIALS_ID,
            usernameVariable: 'ART_USER', passwordVariable: 'ART_PASS')]) {
        // set +x keeps the printf arguments out of the step's trace. The two
        // variables are left for the agent's shell to expand.
        def feed = "set +x\nprintf 'machine ${ARTIFACTORY_DOCKER_HOST} login %s password %s\\n' \"\$ART_USER\" \"\$ART_PASS\" | "
        Utils.exec(pipeline, timeout: false, numRetries: 2, noNVDFEvent: true,
            script: feed + Utils.sshUserCmd(remote, runWrite))
    }
}

// Removes that directory when the collect and merge steps have ended, or when the
// write or one of the steps has failed. A job that is still queued then fails at
// its image import. A failed removal is logged and not raised, so that it does not
// take the place of the jobs' own outcome. An interrupted build is not held back.
def removeEnrootCredentials(pipeline, remote, String configDir)
{
    try {
        Utils.exec(pipeline, timeout: false, numRetries: 1,
            script: Utils.sshUserCmd(remote, "\"rm -rf ${configDir}\""))
    } catch (InterruptedException e) {
        throw e
    } catch (Throwable e) {
        pipeline.echo("enroot credentials not removed from ${configDir}: ${e.message}")
    }
}

// ---------------------------------------------------------------------------
// SLURM profile generation: fan out perf-harness runs (one per workload, BOLT
// hook enabled) then a single cross-workload merge (slurm_merge.sh).
// ---------------------------------------------------------------------------
// readHelper: local copy of jenkins/scripts/fetch_build_artifact.sh from the run's
// commit; the tarball download below runs it on the cluster frontend.
def submitProfileGen(pipeline, String readHelper)
{
    // The tarball to profile. The primary location is resolved once here and used
    // to read it, to promote the profile bundle, and to publish the BOLTed build
    // back.
    def primary = llmArtifactsPrimary()
    pipeline.echo("Input tarball: ${trtllm_utils.llmArtifactsLayoutPath(ARTIFACT_PATH)}/${BOLT_TARNAME} (read from ${primary} first)")

    SlurmPartition partition = SlurmConfig.resolvePlatform(SLURM_PLATFORM)
    SlurmCluster cluster = SlurmConfig.clusterConfig[partition.clusterName]
    def scratch = cluster.scratchPath ?: "/lustre/fs1/portfolios/coreai/projects/coreai_tensorrt_ci"
    // Ephemeral workspaces live under the service-user dir on the lustre root
    // (NOT the project root directly, and NOT $HOME which is size-limited).
    // BUILD_TAG alone isn't unique across Jenkins instances, so key the path on
    // the instance name too (jobs on different instances can share BUILD_TAGs).
    def instanceName = (env.JENKINS_URL ?: Jenkins.instance.rootUrl).replaceAll(/\/+$/, '').tokenize('/').last()
    def ws = "${scratch}/users/svc_tensorrt/bolt-ci/${BRANCH}/${TRIPLE}/${instanceName}/${env.BUILD_TAG}"
    // Run-level shared fdata root: each workload writes $fdataRoot/<workload>/<host>,
    // the single merge job globs across all of them and packages into _bundle.
    def fdataRoot = "${ws}/runs/profile-fdata"
    def outDir = "${fdataRoot}/_bundle"
    def bundle = "${outDir}/bolt-profile-${BOLT_REF}-${TRIPLE}.tar.gz"

    // Scripts too long for the ssh command line are written here, beside the read
    // helper, before bashRemoteScriptFile copies them to the cluster.
    def localScriptDir = readHelper.substring(0, readHelper.lastIndexOf('/'))

    // Bootstrap on the frontend from that tarball (the only agent->cluster file
    // copies are the read helper and the bootstrap scripts): extract the full
    // source tree + wheel (the perf harness runs from the checkout,
    // install_mode=wheel), and stage llvm-bolt once
    // (shared, reused by the per-node instrument hook + merge). The merge job
    // mounts scripts/bolt directly from the extracted tree (no separate copy).
    // Then fan out one perf-harness run per workload, and merge once.
    CloudManager.withSlurmSshCredentials(pipeline, partition.clusterName, cluster) { remote ->
        // 1) Bootstrap on the frontend as SEPARATE commands with NO timeout: the
        //    tarball download is a multi-GB cross-region transfer, and Utils.exec
        //    defaults to a 10-min timeout, so pass timeout:false on each.
        Utils.exec(pipeline, timeout: false, numRetries: 2,
            script: Utils.sshUserCmd(remote, "\"mkdir -p ${ws}/builds ${ws}/runs\""))

        // Download the build tarball (Artifactory) and, later, llvm-bolt (GitHub)
        // to the cluster frontend. A single curl stream is throughput-capped by RTT
        // on a high-latency cross-region link (one TCP window can't fill a fat, far
        // pipe) -- in practice the llvm-bolt pull alone took ~15 min. aria2c would
        // fix this with segmented range downloads but isn't installed on these
        // clusters, so fetch_verified() does the same with stock tools only (curl +
        // xargs + coreutils): HEAD-probe for size + range support, fan out PARTS
        // ranged `curl -r` GETs via `xargs -P`, reassemble, verify. Falls back to a
        // single-stream curl when the server doesn't advertise byte ranges or on
        // ANY failure, so nothing regresses. artifactory.nvidia.com and GitHub both
        // redirect downloads to a CDN on another host. Each single-stream attempt
        // follows the redirect; only when the CDN answers HTTP 403 does the attempt
        // ask again, once, with X-JFrog-Download-Redirect-To: None, which makes
        // Artifactory send the file itself (other servers ignore the header). Any
        // other failure fails the attempt: a connection error, a stall, any other
        // status (a 403 from the URL's own host too), or a failed request without
        // the redirect. A failed attempt is followed by another from the URL, up to
        // 10 more, 15 s apart. The header goes out only right after a CDN 403, at
        // most once per attempt (11 times in all). The other Artifactory location
        // is never tried. Logs name hosts only: a redirect target can be a signed
        // CDN URL, whose query string is a short-lived credential. Defined once
        // here, reused for BOTH downloads. NO resume on retry (append is a
        // corruption vector); the per-file verify (gzip -t + SHA-1 / tar -tJf)
        // catches truncation/corruption.
        // Credentials come only from FETCH_NETRC, which the tarball stage sets for
        // a URL on the aws location, so the llvm-bolt download stays anonymous. curl
        // applies a netrc entry only to the host it names, so the CDN never gets them.
        // Each curl call starts with -q, which keeps curl from reading a curlrc: one
        // could turn on output that shows the Authorization header or a signed URL.
        def boltFetchLib = '''
            _verify_txz() { tar -tJf "$1" >/dev/null 2>&1; }
            # _bolt_range_download URL DEST PARTS -> 0 if the whole file was fetched
            # via parallel byte ranges (size-verified), else 1 (nothing usable).
            _bolt_range_download() {
                local url="$1" dest="$2" parts="$3"
                local hdr total accept
                # HEAD (not a ranged GET) so a server that ignores Range can't make
                # us stream the whole file just to probe; -L follows the redirect to
                # the storage/CDN backend; || true so a probe miss doesn't trip set -e.
                hdr=$(curl -q -fsSL -I --retry 5 --retry-all-errors ${FETCH_NETRC:+--netrc-file "$FETCH_NETRC"} \\
                          "$url" 2>/dev/null | tr -d '\\r' || true)
                total=$(printf '%s\\n' "$hdr" | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
                accept=$(printf '%s\\n' "$hdr" | awk 'tolower($1)=="accept-ranges:"{v=tolower($2)} END{print v}')
                case "$total" in ''|*[!0-9]*) return 1 ;; esac
                [ "$total" -gt 0 ] || return 1
                [ "$accept" = "bytes" ] || return 1
                local chunk=$(( (total + parts - 1) / parts ))
                local ranges; ranges=$(mktemp)
                local i start end
                for i in $(seq 0 $((parts - 1))); do
                    start=$(( i * chunk ))
                    [ "$start" -ge "$total" ] && break
                    end=$(( start + chunk - 1 ))
                    [ "$end" -ge "$total" ] && end=$(( total - 1 ))
                    printf '%s %s %s\\n' "$i" "$start" "$end" >> "$ranges"
                done
                # One ranged curl per chunk, PARTS at a time. $0/$1/$2 = i/start/end
                # (xargs -n 3); URL/DEST/NETRC come from the inline-exported environment.
                if ! BOLT_FETCH_URL="$url" BOLT_FETCH_DEST="$dest" BOLT_FETCH_NETRC="${FETCH_NETRC:-}" \\
                     xargs -P "$parts" -n 3 bash -c '
                         curl -q -fsSL --retry 10 --retry-all-errors --retry-delay 5 \\
                              ${BOLT_FETCH_NETRC:+--netrc-file "$BOLT_FETCH_NETRC"} \\
                              -r "$1-$2" -o "$BOLT_FETCH_DEST.part.$0" "$BOLT_FETCH_URL"
                     ' < "$ranges"; then
                    rm -f "$ranges" "$dest".part.*
                    return 1
                fi
                : > "$dest"
                while read -r i start end; do
                    local part="$dest.part.$i"
                    local want=$(( end - start + 1 ))
                    [ -f "$part" ] || { rm -f "$ranges" "$dest".part.*; return 1; }
                    local got; got=$(stat -c %s "$part" 2>/dev/null || echo 0)
                    [ "$got" -eq "$want" ] || { rm -f "$ranges" "$dest".part.*; return 1; }
                    cat "$part" >> "$dest"; rm -f "$part"
                done < "$ranges"
                rm -f "$ranges"
                local final; final=$(stat -c %s "$dest" 2>/dev/null || echo 0)
                [ "$final" -eq "$total" ] || return 1
                return 0
            }
            # _bolt_url_host URL -> the lower-case host[:port] of URL.
            _bolt_url_host() {
                local rest="${1#*://}"
                rest="${rest%%[/?#]*}"
                rest="${rest##*@}"
                printf '%s\\n' "${rest,,}"
            }
            # _bolt_get URL DEST [CURL OPTION...] -> one GET of URL into DEST that follows
            # redirects, with FETCH_NETRC's entry for URL's host. curl does not retry it,
            # and without -f it exits 0 whatever the HTTP status. Sets BOLT_STATUS (the
            # last answer's status, 000 when none arrived) and BOLT_FINAL_HOST (the host
            # of the last URL requested: that URL can be a signed CDN URL, so only its
            # host is kept), and returns curl's exit status.
            _bolt_get() {
                local url="$1" dest="$2" out rc=0
                shift 2
                rm -f "$dest"
                out=$(curl -q -sSL --connect-timeout 60 --speed-time 120 --speed-limit 10000 \\
                           ${FETCH_NETRC:+--netrc-file "$FETCH_NETRC"} "$@" \\
                           -w '%{http_code} %{url_effective}' -o "$dest" "$url") || rc=$?
                BOLT_STATUS=${out%% *}
                BOLT_FINAL_HOST=$(_bolt_url_host "${out#* }")
                return "$rc"
            }
            # _bolt_single_stream URL DEST HOST -> one attempt at downloading URL, whose
            # host is HOST, into DEST: 0 when DEST holds a 200 answer, else 1 with the
            # reason in BOLT_FETCH_FAILURE.
            _bolt_single_stream() {
                local url="$1" dest="$2" host="$3" rc=0
                _bolt_get "$url" "$dest" || rc=$?
                if [ "$rc" -ne 0 ]; then
                    # The status can be an earlier hop's, so only the last host is named.
                    BOLT_FETCH_FAILURE="download from ${BOLT_FINAL_HOST:-$host} failed (curl exit $rc)"
                    return 1
                fi
                if [ "$BOLT_STATUS" = 200 ]; then
                    return 0
                fi
                if [ "$BOLT_STATUS" != 403 ] || [ "$BOLT_FINAL_HOST" = "$host" ]; then
                    # Any other status, a 403 from URL's own host among them.
                    BOLT_FETCH_FAILURE="download answered HTTP $BOLT_STATUS from $BOLT_FINAL_HOST"
                    return 1
                fi
                # The CDN that URL's host redirected to rejected the request, which says
                # nothing about the credential. Ask URL's host for the file itself:
                # Artifactory honors X-JFrog-Download-Redirect-To: None.
                echo "[INFO] $BOLT_FINAL_HOST rejected the redirected download (HTTP 403); downloading from $host without the redirect."
                _bolt_get "$url" "$dest" -H 'X-JFrog-Download-Redirect-To: None' || rc=$?
                if [ "$rc" -ne 0 ]; then
                    BOLT_FETCH_FAILURE="download from $host without the redirect failed (curl exit $rc)"
                    return 1
                fi
                if [ "$BOLT_STATUS" = 200 ]; then
                    return 0
                fi
                BOLT_FETCH_FAILURE="download from $host without the redirect answered HTTP $BOLT_STATUS from $BOLT_FINAL_HOST"
                return 1
            }
            # fetch_verified URL DEST VERIFY... : parallel fetch, else a single-stream
            # download, then `VERIFY DEST`. Reads PARTS (default 16) and FETCH_NETRC
            # (netrc for URL's host; unset or empty sends none). On any failure it
            # removes DEST and returns 1, also when the caller runs under set -e.
            fetch_verified() {
                local url="$1" dest="$2"; shift 2
                local parts="${PARTS:-16}"
                if _bolt_range_download "$url" "$dest" "$parts" && "$@" "$dest"; then
                    echo "[INFO] fetched via ${parts}-way parallel: $dest"
                    return 0
                fi
                echo "[INFO] parallel fetch unavailable/failed; single-stream curl: $dest"
                # A failed attempt, whatever the cause, is followed by another from URL,
                # through the redirect: up to `retries` more, `retry_delay` seconds apart.
                # A file that fails VERIFY is not downloaded again.
                local host attempt=1 retries=10 retry_delay=15
                local attempts=$((retries + 1))
                host=$(_bolt_url_host "$url")
                until _bolt_single_stream "$url" "$dest" "$host"; do
                    if [ "$attempt" -ge "$attempts" ]; then
                        echo "[ERROR] single-stream attempt $attempt of $attempts: $BOLT_FETCH_FAILURE: $dest" >&2
                        rm -f "$dest"
                        return 1
                    fi
                    echo "[INFO] single-stream attempt $attempt of $attempts: $BOLT_FETCH_FAILURE; retrying in ${retry_delay}s."
                    attempt=$((attempt + 1))
                    sleep "$retry_delay"
                done
                if ! "$@" "$dest"; then
                    echo "[ERROR] verification failed: $dest" >&2
                    rm -f "$dest"
                    return 1
                fi
                return 0
            }
        '''.stripIndent()
        // The read helper (copied into the workspace by the download stage) locates
        // the tarball: `--exists` looks on the primary location first and on the
        // other one only when the file is absent there, and prints the URL and SHA-1
        // of the copy it found, which fetch_verified then downloads and checks.
        // Jenkins environment variables do not reach the cluster, so the script
        // exports what the helper reads. If a prior run against THIS artifactPath
        // already published the BOLTed build as canonical, publishBoltedCanonical
        // preserved the original as unbolted-<tarball>. Prefer it so we profile/BOLT
        // the un-BOLTed input rather than double-BOLTing. Inert for a fresh
        // artifactPath (no unbolted- object), where canonical IS the un-BOLTed build.
        // Reads use the publishing credential, the one the pipelines publish build artifacts with.
        def awsCredentialId = LLM_ARTIFACTS_LOCATIONS.aws.credential
        def readNetrc = "${ws}/builds/${BOLT_TARNAME}.netrc"
        def tarStage = """
            INPUT_DIR='${ARTIFACT_PATH}'
            TARNAME='${BOLT_TARNAME}'
            FETCH_HELPER='${ws}/fetch_build_artifact.sh'
            FETCH_ABSENT=${FETCH_ABSENT}
            AWS_ROOT='${LLM_ARTIFACTS_LOCATIONS.aws.root}/'
            DEST='${ws}/builds/${BOLT_TARNAME}'
            PARTS=16
            export LLM_ARTIFACTS_PRIMARY='${primary}'
            export ARTIFACTORY_NETRC='${readNetrc}'
            export ARTIFACTORY_CREDENTIAL_ID='${awsCredentialId}'
        """.stripIndent() + boltFetchLib + '''
            set -e
            # The netrc arrives on stdin; the trap removes it however this exits.
            trap 'rm -f "$ARTIFACTORY_NETRC"' EXIT
            (umask 077 && cat > "$ARTIFACTORY_NETRC")
            chmod 600 "$ARTIFACTORY_NETRC"
            # FETCH_ABSENT from the helper means the file is on neither location. Other
            # failures (a rejected credential, or a transfer that failed after its own
            # retries) end the stage with the helper's exit code; the helper has logged why.
            rc=0
            RESOLVED=$(bash "$FETCH_HELPER" --exists "$INPUT_DIR/unbolted-$TARNAME") || rc=$?
            if [ "$rc" -eq 0 ]; then
                echo "[INFO] found unbolted-$TARNAME; using it as the un-BOLTed input (avoids double-BOLT on reuse)"
            elif [ "$rc" -eq "$FETCH_ABSENT" ]; then
                echo "[INFO] no unbolted-$TARNAME; using $TARNAME as the un-BOLTed input"
                rc=0
                RESOLVED=$(bash "$FETCH_HELPER" --exists "$INPUT_DIR/$TARNAME") || rc=$?
                if [ "$rc" -eq "$FETCH_ABSENT" ]; then
                    echo "[ERROR] input tarball missing: neither unbolted-$TARNAME nor $TARNAME exists on either location" >&2
                fi
            fi
            [ "$rc" -eq 0 ] || exit "$rc"
            URL=${RESOLVED%% *}
            SHA1=${RESOLVED##* }
            # Credentials go to the aws location only; urm is read anonymously.
            FETCH_NETRC=
            case "$URL" in "$AWS_ROOT"*) FETCH_NETRC=$ARTIFACTORY_NETRC ;; esac
            # The archive check, then the SHA-1 that the serving location reported.
            _verify_input() {
                gzip -t "$1" || return 1
                [ "$(sha1sum "$1" | cut -d' ' -f1)" = "$SHA1" ] && return 0
                echo "[ERROR] $1 does not match SHA-1 $SHA1 reported for $URL" >&2
                return 1
            }
            fetch_verified "$URL" "$DEST" _verify_input
        '''.stripIndent()
        // Stage llvm-bolt into the shared ${ws}/builds/llvm (the per-node instrument
        // hook via BOLT_LLVM_DIR and the merge job both reuse it). The GitHub
        // download is amortized by a PERSISTENT version-keyed cache on lustre:
        // llvm-bolt is pinned + immutable, so -- unlike the per-commit build tarball
        // -- it's safe to cache forever. Pull from GitHub once per version/arch,
        // then every later run just does a local lustre extract from the cached
        // .tar.xz (no WAN). The one-time fetch reuses fetch_verified().
        def llvmArch = (TARGET_ARCH == AARCH64_TRIPLE) ? "ARM64" : "X64"
        // Cache lives OUTSIDE the bolt-ci retention root (purged at depth 4 after 7
        // days) so the per-run workspace reaper can't delete it.
        def llvmCacheDir = "${scratch}/users/svc_tensorrt/bolt-cache/llvm"
        // The pin is read from the extracted tree (this stage runs after "Bootstrap:
        // extract tarball"), so the collect hook, the merge job and this bootstrap
        // all resolve the same llvm-bolt from one file. Tarball name and cache key
        // are therefore built shell-side, where the version is known.
        def llvmStage = """
            . '${ws}/TensorRT-LLM/src/scripts/bolt/internal/llvm_bolt_version.sh'
            LLVM_TB="LLVM-\${LLVM_BOLT_VERSION}-Linux-${llvmArch}.tar.xz"
            LLVM_URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-\${LLVM_BOLT_VERSION}/\${LLVM_TB}"
            LLVM_CACHE_DIR='${llvmCacheDir}'
            LLVM_CACHE_TB="${llvmCacheDir}/\${LLVM_TB}"
            LLVM_DIR='${ws}/builds/llvm'
            PARTS=16
        """.stripIndent() + boltFetchLib + '''
            set -e
            if [ -x "$LLVM_DIR/bin/llvm-bolt" ]; then
                echo '[INFO] llvm-bolt already staged this run'
            else
                mkdir -p "$LLVM_DIR" "$LLVM_CACHE_DIR"
                if [ -f "$LLVM_CACHE_TB" ] && tar -tJf "$LLVM_CACHE_TB" >/dev/null 2>&1; then
                    echo "[INFO] llvm-bolt cache HIT: $LLVM_CACHE_TB"
                else
                    echo "[INFO] llvm-bolt cache MISS; one-time parallel fetch from GitHub"
                    tmp=$(mktemp "$LLVM_CACHE_DIR/.llvm.XXXXXX")
                    fetch_verified "$LLVM_URL" "$tmp" _verify_txz
                    # Atomic publish on the same FS: concurrent first-runs may both
                    # fetch, but rename is atomic so readers never see a partial file.
                    mv -f "$tmp" "$LLVM_CACHE_TB"
                fi
                echo "[INFO] extracting llvm-bolt from cache -> $LLVM_DIR"
                tar -xJf "$LLVM_CACHE_TB" -C "$LLVM_DIR" --strip-components=1
            fi
        '''.stripIndent()

        // Bootstrap SEQUENTIALLY, each its own stage() for per-phase Blue Ocean
        // durations. Kept sequential rather than a second parallel{} block: Blue
        // Ocean renders only one parallel per declarative stage, so a parallel
        // bootstrap (a second parallel alongside the collect fan-out) dropped later
        // stages from the UI. The real transfer wins (parallel chunked downloads +
        // the llvm cache) live INSIDE these stages; only the tarball<->llvm overlap
        // is lost -- marginal, especially on a cache HIT (a quick local extract).
        // bashWrappedRemoteCmd: not all clusters default to bash, so wrap the scripts.
        stage("Bootstrap: download tarball") {
            Utils.copyFileToRemoteHost(pipeline, remote, readHelper, "${ws}/fetch_build_artifact.sh")
            def runDownload = bashRemoteScriptFile(pipeline, remote, tarStage,
                "${localScriptDir}/download_tarball.sh", "${ws}/builds/${BOLT_TARNAME}.fetch.sh")
            // The credential reaches the cluster as in promoteBundle(): a netrc
            // rendered from shell variables on the agent and fed over ssh stdin,
            // never part of the script text. set +x keeps the printf arguments out of
            // the step's trace.
            def awsHost = LLM_ARTIFACTS_LOCATIONS.aws.root.replaceFirst(/^https?:\/\//, "").tokenize('/').first()
            pipeline.withCredentials([pipeline.usernamePassword(credentialsId: awsCredentialId,
                    usernameVariable: 'ART_USER', passwordVariable: 'ART_PASS')]) {
                def feed = "set +x\nprintf 'machine ${awsHost} login %s password %s\\n' \"\$ART_USER\" \"\$ART_PASS\" | "
                Utils.exec(pipeline, timeout: false, numRetries: 2, noNVDFEvent: true,
                    script: feed + Utils.sshUserCmd(remote, runDownload))
            }
        }
        // Extract the full source tree + wheel (packs the build commit's
        // TensorRT-LLM/src). The perf harness runs from this checkout
        // (jenkins/scripts/perf + tests/scripts/perf-sanity), install_mode=wheel
        // uses the bundled wheel, and scripts/bolt (merge TOOLKIT_HOST) is here.
        stage("Bootstrap: extract tarball") {
            Utils.exec(pipeline, timeout: false, numRetries: 2,
                script: Utils.sshUserCmd(remote, "\"tar -xf ${ws}/builds/${BOLT_TARNAME} -C ${ws} TensorRT-LLM\""))
        }
        stage("Bootstrap: stage llvm-bolt") {
            def runLlvmStage = bashRemoteScriptFile(pipeline, remote, llvmStage,
                "${localScriptDir}/stage_llvm_bolt.sh", "${ws}/builds/stage_llvm_bolt.sh")
            Utils.exec(pipeline, timeout: false, numRetries: 2,
                script: Utils.sshUserCmd(remote, runLlvmStage))
        }

        // 2) Fan-out: ONE perf-sanity run per workload (Jenkins parallel{}).
        //    Each drives the perf harness (run_disagg.sh) for its test id, with
        //    the BOLT POST_INSTALL_HOOK swapping in instrumented libs so the run
        //    emits .fdata under $FDATA_ROOT/<workload>/<host>. submit.py sizes the
        //    SLURM allocation from the config, so we don't pass node counts.
        def modelsRoot = env.boltModelsRoot ?: "${scratch}/llm-models"
        def trtllmSrc = "${ws}/TensorRT-LLM/src"
        def imageEnroot = enrootImage(LLM_DOCKER_IMAGE)
        // enroot's registry sign-in for the collect and merge jobs (see
        // writeEnrootCredentials). Beside the workspace and not in it, because the
        // jobs mount the workspace into their containers. For a branch name without
        // a "/", the retention purge below works at this depth, so a later run that
        // reaches it removes what a killed run left behind.
        def enrootConfigDir = "${ws}.enroot"
        // Cluster values for the harness .conf, AUTO-DERIVED from the same resolved
        // SLURM partition the merge job uses -- so a plain `/bot run` works with
        // nothing to set by hand. `partition.name` is the SLURM partition name
        // (getPartitionArgs builds `--partition=<name>` from it); mounts default to
        // the workspace + models (covers hook, llvm, fdata -- all under ws).
        // Overridable via param/env if a run ever needs a different partition.
        def harnessPartition = params.boltHarnessPartition ?: env.boltHarnessPartition ?: partition.name
        def harnessMounts = params.boltHarnessMounts ?: env.boltHarnessMounts ?: "${ws}:${ws},${modelsRoot}:${modelsRoot}"
        // The merge job still uses our own slurm_merge.sh (not the harness).
        def partArgs = "${partition.additionalArgs} ${SlurmConfig.getTimeArgs(partition)} ${SlurmConfig.getPartitionArgs(partition)}"
        // The merge job is 100% CPU (merge-fdata, .fdata->.yaml, packaging,
        // apply_bolt.py), so submit it to the CPU partition instead of holding a GPU
        // node idle. Not partArgs: that carries the GPU partition's --gpus* flags,
        // and these clusters reject a zero GPU request, so a CPU job must omit them
        // entirely. Only the partition goes on the CLI (overriding slurm_merge.sh's
        // #SBATCH header) so boltMergePartition can retarget it; account and wall
        // time stay in the header, which is submitted from this same commit.
        def mergePartition = params.boltMergePartition ?: env.boltMergePartition ?: "cpu"
        def mergeArgs = "--partition=${mergePartition}"

        // Wrap each branch in a stage() so Blue Ocean renders one parallel stage
        // per workload (named "Collect: <workload>").
        def branches = [:]
        BOLT_WORKLOADS.each { wl ->
            branches["Collect: ${wl.name}"] = {
                stage("Collect: ${wl.name}") {
                    def jid = submitHarnessWorkload(pipeline, remote, ws, fdataRoot, trtllmSrc,
                                                    modelsRoot, imageEnroot, enrootConfigDir,
                                                    harnessPartition, harnessMounts, wl)
                    pipeline.echo("workload ${wl.name}: submitted perf-harness job ${jid}")
                    pollSlurm(pipeline, remote, jid, "collect:${wl.name}")
                }
            }
        }
        try {
            // Inside the try, so that the finally also removes a directory whose
            // write did not finish.
            writeEnrootCredentials(pipeline, remote, enrootConfigDir, localScriptDir, "${ws}/builds")
            parallel(branches)
            pipeline.echo("All ${BOLT_WORKLOADS.size()} collect job(s) COMPLETED; starting cross-workload merge.")

            // 3) Single merge job: gather every workload's .fdata -> merge -> package.
            //    Wrapped in its own stage() so it shows as a distinct marker in
            //    Blue Ocean after the parallel collect fan-out.
            stage("Merge + Package") {
                def mid = submitMerge(pipeline, remote, ws, fdataRoot, outDir, mergeArgs, enrootConfigDir)
                pipeline.echo("submitted merge job ${mid}")
                pollSlurm(pipeline, remote, mid, "merge")
                pipeline.echo("Merge COMPLETED. Bundle: ${bundle}")
            }
        } finally {
            removeEnrootCredentials(pipeline, remote, enrootConfigDir)
        }
        // Promote the packaged bundle. Opt-in (PROMOTE defaults false), so a
        // plain generate-and-consume run publishes nothing. Runs BEFORE the
        // retention delete below: promote first, then reclaim scratch.
        if (PROMOTE == "true") {
            stage("Promote") {
                promoteBundle(pipeline, remote, bundle, primary, localScriptDir)
            }
        } else {
            pipeline.echo("PROMOTE=false: skipping Artifactory promote of ${bundle}")
        }

        // Publish the freshly BOLTed build back to the input artifactPath under the
        // CANONICAL name (unbolted-<tarball> preserved), so downstream consumers of
        // that build get BOLT transparently. The merge job (APPLY_PROFILES=true)
        // already produced ${outDir}/bolt-${BOLT_TARNAME} natively on the aarch64
        // cluster node; without this it is reclaimed by the retention sweep below.
        // Runs BEFORE that sweep. Coupled to PROMOTE so only the postmerge producer
        // (which promotes the bundle) repushes a canonical -- a premerge
        // generate-and-consume run (promote=false) never does, even with the toggle
        // on. Gated off by default (PUBLISH_BOLTED_CANONICAL).
        if (PUBLISH_BOLTED_CANONICAL && APPLY_PROFILES == "true" && PROMOTE == "true") {
            stage("Publish BOLTed build as canonical") {
                publishBoltedCanonical(pipeline, remote,
                    "${outDir}/bolt-${BOLT_TARNAME}",       // bolted build from the merge job
                    "${ws}/builds/${BOLT_TARNAME}",         // un-BOLTed input on the cluster
                    primary, BOLT_TARNAME, localScriptDir)
            }
        } else if (!PUBLISH_BOLTED_CANONICAL) {
            pipeline.echo("PUBLISH_BOLTED_CANONICAL=false: not repushing a BOLTed canonical tarball.")
        }

        // Retention: best-effort purge of workspaces older than 7 days so scratch
        // doesn't grow unbounded across runs. Depth 4 under the bolt-ci root maps
        // to <BRANCH>/<TRIPLE>/<instance>/<BUILD_TAG>, i.e. one per-run workspace.
        def retentionRoot = "${scratch}/users/svc_tensorrt/bolt-ci"
        Utils.exec(pipeline, timeout: false, numRetries: 1,
            script: Utils.sshUserCmd(remote,
                b64BashRemoteCmd("find ${retentionRoot} -mindepth 4 -maxdepth 4 -type d -mtime +7 -exec rm -rf {} + 2>/dev/null || true")))
    }
    return bundle
}

// ---------------------------------------------------------------------------
// Fan-out helpers. Top-level methods (not closures) so they are CPS-safe to call
// from parallel{} branches. Each submits via the BSL SSH primitives and returns
// the parsed SLURM job id; pollSlurm blocks until the job reaches a terminal
// state and FAILS on anything other than COMPLETED|0:0 (no fallback by design).
// ---------------------------------------------------------------------------
// Drive the perf-sanity harness (run_disagg.sh) for one workload's test id, with
// the BOLT POST_INSTALL_HOOK enabled so the run's ctx/gen worker(s) load
// instrumented libs and emit .fdata to $FDATA_ROOT/<name>/<host>. Writes a
// per-workload .conf, runs the harness (which sbatches), and returns the SLURM
// job id it recorded. submit.py derives runtime mode + node count from the config.
def submitHarnessWorkload(pipeline, remote, String ws, String fdataRoot, String trtllmSrc,
                          String modelsRoot, String imageEnroot, String enrootConfigDir,
                          String harnessPartition, String harnessMounts, Map wl)
{
    def workDir = "${ws}/harness/${wl.name}"
    def conf = "${workDir}/bolt.conf"
    def hook = "${trtllmSrc}/scripts/bolt/internal/perf_instrument_hook.sh"
    def runDisagg = "${trtllmSrc}/jenkins/scripts/perf/local/run_disagg.sh"
    // SLURM wall-time for each collect job. Default 4h (this cluster's max): the
    // instrumented workload runs much slower than an uninstrumented one, so the
    // old run_disagg.sh default of 2h is too tight for the heavier cases.
    // Overridable via param/env if a cluster allows more/less.
    def harnessTimeLimit = params.boltHarnessTimeLimit ?: env.boltHarnessTimeLimit ?: '04:00:00'

    // Resolve the wheel path up front (separate ssh) so we bake a literal path
    // into the conf -- avoids a $(...) in the heredoc that the agent shell would
    // otherwise evaluate before the command reaches the cluster.
    def wheel = Utils.exec(pipeline, timeout: false, returnStdout: true, numRetries: 1,
        script: Utils.sshUserCmd(remote,
            "\"ls ${ws}/TensorRT-LLM/tensorrt_llm-*.whl | head -1\"")).trim()

    // Generate the .conf, then run the harness with the BOLT hook wired in.
    // Values are Groovy-interpolated; bashWrappedRemoteCmd avoids depending on
    // the cluster login shell being bash (heredoc + multi-line script).
    def script = """
        set -e
        mkdir -p ${workDir}
        cat > ${conf} <<'CONF'
trtllm=${trtllmSrc}
work_dir=${workDir}
partition=${harnessPartition}
account=coreai_tensorrt_ci
image=${imageEnroot}
mounts=${harnessMounts}
llm_models_path=${modelsRoot}
install_mode=wheel
wheel_path=${wheel}
test_id=${wl.testId}
time_limit=${harnessTimeLimit}
CONF
        export POST_INSTALL_HOOK=${hook}
        # The hook instruments the installed TRT-LLM libs at install time; the
        # workload then runs once and emits .fdata under \$BOLT_FDATA_DIR/<host>.
        # TLLM_BOLT_CLEAR_COUNTERS=1 makes the workload zero BOLT counters
        # after warmup (see tensorrt_llm/_torch/bolt_profiling.py) so the profile
        # excludes startup/JIT. Forwarded as an in-container export -> reaches the
        # ranks for single-node agg workloads; multi-node also needs a
        # --container-env passthrough (follow-up).
        # TRITON_CACHE_DIR / CUDA_CACHE_PATH: aws-dfw containers ship a dangling
        # ~/.triton symlink (oci-hsg pre-provisioned the node-local target; aws-dfw
        # does not), so Triton's os.makedirs('/root/.triton/cache') raises
        # FileNotFoundError and the worker dies during warmup. Point the JIT caches
        # at node-local /tmp (always exists, not a broken symlink) so makedirs
        # succeeds. Cold per job -> JIT still happens in warmup (good for BOLT).
        export EXTRA_CONTAINER_EXPORTS='BOLT_FDATA_DIR=${fdataRoot}/${wl.name};BOLT_LLVM_DIR=${ws}/builds/llvm;TLLM_BOLT_CLEAR_COUNTERS=1;TLLM_BOLT_CLEAR_STRICT=1;BOLT_CLEAR_OFFSETS_FILE=/tmp/bolt_clear_offsets.txt;TRITON_CACHE_DIR=/tmp/bolt-triton-cache;CUDA_CACHE_PATH=/tmp/bolt-cuda-cache;DG_JIT_CACHE_DIR=/tmp/bolt-dg-cache;BOLT_ITER_MULT=${BOLT_ITER_MULT}'
        # sbatch hands this on to the job, where enroot reads its registry sign-in.
        export ENROOT_CONFIG_PATH=${enrootConfigDir}
        bash ${runDisagg} -c ${conf}
        # run_disagg records '<jobid>|<test_id>' lines; emit the (single) job id.
        cut -d'|' -f1 ${workDir}/slurm_jobs.txt | head -1
    """.stripIndent()
    return Utils.exec(pipeline, timeout: false, returnStdout: true, numRetries: 1,
                      script: Utils.sshUserCmd(remote, b64BashRemoteCmd(script))).trim().readLines().last().trim()
}

def submitMerge(pipeline, remote, String ws, String fdataRoot, String outDir, String partArgs,
                String enrootConfigDir)
{
    // Match the enroot URI form used for the collect jobs (imageEnroot): pyxis
    // expects <host>#<path>, not <host>/<path>.
    def mergeImage = enrootImage(LLM_DOCKER_IMAGE)
    // Point TOOLKIT_HOST at the extracted tree (no separate ${ws}/toolkit copy).
    def toolkitHost = "${ws}/TensorRT-LLM/src/scripts/bolt"
    def cmd = "cd ${toolkitHost} && " +
        "CONTAINER_IMAGE=${mergeImage} ENROOT_CONFIG_PATH=${enrootConfigDir} " +
        "WORKSPACE=${ws} TOOLKIT_HOST=${toolkitHost} BUILDS_HOST=${ws}/builds " +
        "BOLT_REF=${BOLT_REF} TRIPLE=${TRIPLE} TARBALL_NAME=${BOLT_TARNAME} " +
        "FDATA_ROOT=${fdataRoot} OUT_DIR=${outDir} BOLT_APPLY=${APPLY_PROFILES == 'true' ? '1' : '0'} " +
        "sbatch --parsable --nodes=1 ${partArgs} internal/slurm_merge.sh"
    return Utils.exec(pipeline, timeout: false, returnStdout: true, numRetries: 1,
                      script: Utils.sshUserCmd(remote, b64BashRemoteCmd(cmd))).trim().tokenize(';')[0].trim()
}

def pollSlurm(pipeline, remote, String jobId, String label)
{
    // No timeout: SLURM enforces the job time limit; the outer stage timeout is
    // the backstop. FAIL on any non-COMPLETED terminal state (no fallback).
    waitUntil(initialRecurrencePeriod: 60000) {
        def st = Utils.exec(pipeline, returnStdout: true, numRetries: 3, timeout: false,
            script: Utils.sshUserCmd(remote,
                "\"sacct -j ${jobId} --format=State,ExitCode -Pn --allocations | head -1\"")).trim()
        pipeline.echo("[${label}] job ${jobId}: ${st}")
        // Empty: not registered in the accounting DB yet, or a transient blip.
        if (st.isEmpty()) { return false }
        // split() drops trailing empties, so an all-empty row yields a 0-length
        // array; guard it rather than risk an exception failing the stage.
        def fields = st.split(/\|/)
        // State can carry a suffix ("CANCELLED by 12345"), so compare the first
        // token only -- same parse as L0_Test.groovy's `cut -f1 | awk '{print $1}'`.
        def stateTokens = fields.size() > 0 ? fields[0].trim().toUpperCase().tokenize() : []
        if (stateTokens.isEmpty()) { return false }
        def state = stateTokens[0]
        def exitCode = fields.size() > 1 ? fields[1].trim() : ""
        if (SLURM_NON_TERMINAL_STATES.contains(state)) { return false }
        if (state != "COMPLETED" || exitCode != "0:0") {
            error("BoltProfileGen: SLURM job ${jobId} (${label}) did not complete cleanly: ${st}")
        }
        return true
    }
    // The waitUntil wall-clock (what Blue Ocean shows for this stage) lumps SLURM
    // queue wait + actual run time together -- Jenkins can't see inside the
    // scheduler. Split them from sacct so an oversubscribed cluster (long queue)
    // is distinguishable from a genuinely slow job. Diagnostic only.
    logSlurmJobTiming(pipeline, remote, jobId, label)
}

// Best-effort SLURM timing breakdown for a COMPLETED job: queue wait
// (Start-Submit) vs run time (End-Start). Emitted as a single [TIMING] line so
// runs are easy to grep/compare across regions and clusters. NEVER fails the
// caller -- timing is diagnostic, so any sacct/date hiccup is swallowed.
def logSlurmJobTiming(pipeline, remote, String jobId, String label)
{
    try {
        def script = """
            set -o pipefail
            row=\$(sacct -j ${jobId} --format=Submit,Start,End -Pn --allocations | head -1)
            sub=\$(echo "\$row" | cut -d'|' -f1)
            beg=\$(echo "\$row" | cut -d'|' -f2)
            end=\$(echo "\$row" | cut -d'|' -f3)
            ss=\$(date -d "\$sub" +%s 2>/dev/null || echo "")
            bs=\$(date -d "\$beg" +%s 2>/dev/null || echo "")
            es=\$(date -d "\$end" +%s 2>/dev/null || echo "")
            if [ -n "\$ss" ] && [ -n "\$bs" ] && [ -n "\$es" ]; then
                echo "queue=\$((bs-ss))s run=\$((es-bs))s total=\$((es-ss))s"
            else
                echo "unavailable (\$row)"
            fi
        """.stripIndent()
        def t = Utils.exec(pipeline, returnStdout: true, numRetries: 1, timeout: false,
            script: Utils.sshUserCmd(remote, b64BashRemoteCmd(script))).trim()
        pipeline.echo("[TIMING] ${label} job ${jobId}: ${t}")
    } catch (Throwable e) {
        pipeline.echo("[TIMING] ${label} job ${jobId}: timing unavailable (${e.message})")
    }
}

// ---------------------------------------------------------------------------
// Promote the produced bundle to the BOLT profile store, the branch-keyed path
// that premerge pulls `latest` from (apply_latest.sh): the versioned bundle,
// then latest.tar.gz. Runs CLUSTER-SIDE: the frontend already reaches
// Artifactory (it pulled the input tarball), and there is no BSL remote->agent
// download primitive, so uploading in place avoids copying the bundle back to
// the agent just to re-upload it.
//
// `primary` is the primary location ("aws" or "urm"). It gets the required copy:
// a failed request there fails the promotion, and a 401 or 403 names the
// credential. While aws is the primary, urm gets a replica afterwards; a failed
// request there is logged with its HTTP status and changes nothing else, since
// readers ask aws first.
//
// Auth: the publishing credential of each location (username/password). A
// credential MUST NOT be Groovy-interpolated into the script: Utils.exec passes
// the script to pipeline.sh (which echoes it) and, on any retryable failure,
// hands the same string to _postExecNVDFEvent, which uploads it to NVDF, and
// the remote script stays on the cluster as a file.
//
// So the credentials stay SHELL variables: printf runs on the agent, where
// withCredentials has bound them, and only the rendered netrc travels -- over
// ssh stdin, which the remote script reads with `cat`. The netrc holds one
// entry for each location's host, and curl applies an entry only to the host it
// names. printf is a shell builtin and the values are %s arguments rather than
// part of the format string, so there is no `ps` exposure and no risk of a `%`
// in the password being read as a format specifier. noNVDFEvent is belt and
// braces for the telemetry path.
//
// Note this relies on sshUserCmd forwarding stdin (it does not pass ssh -n);
// the same "pipe into sshUserCmd" idiom is used inside the shared lib itself.
// The script goes to the cluster as a file (bashRemoteScriptFile), written
// first under localScriptDir on the agent.
// ---------------------------------------------------------------------------
def promoteBundle(pipeline, remote, String bundle, String primary, String localScriptDir)
{
    def bundleName = bundle.tokenize('/').last()
    // The store's directory as a legacy path: urm's repository name and the path
    // below it. No request carries it as written: llmArtifactsUrl maps it to each
    // location by putting that location's repository in the name's place.
    // pull-latest and resolve-latest in scripts/bolt/internal/artifactory.sh give
    // the read helper the same path, so the two MUST stay identical, or promote
    // writes somewhere the readers never look.
    def promoteDir = "sw-tensorrt-generic/llm-artifacts/bolt-profiles/${BRANCH}/${TRIPLE}"
    def layoutDir = trtllm_utils.llmArtifactsLayoutPath(promoteDir)
    // The targets rule of the other pipeline files (trtllm_utils.llmArtifactsTargets):
    // the primary is the required copy, and urm is a replica while aws is the
    // primary. A rollback to urm has no replica.
    def locations = primary == "aws" ? ["aws", "urm"] : ["urm"]
    def netrc = "${bundle}.netrc"
    def response = "${bundle}.response"
    pipeline.echo("Promoting ${bundleName} -> ${layoutDir}/ (versioned + latest) on ${locations.join(' and ')}")

    // For each location, the required copy first: its part of the remote script,
    // its credential binding, and its netrc entry.
    def uploads = ""
    def bindings = []
    def netrcEntries = []
    for (location in locations) {
        def base = trtllm_utils.llmArtifactsUrl(location, promoteDir)
        def host = base.replaceFirst(/^https?:\/\//, "").tokenize('/').first()
        def repo = LLM_ARTIFACTS_LOCATIONS[location].repo
        def credentialId = LLM_ARTIFACTS_LOCATIONS[location].credential
        def userVariable = "ART_USER_" + location.toUpperCase()
        def passwordVariable = "ART_PASS_" + location.toUpperCase()
        def binding = pipeline.usernamePassword(credentialsId: credentialId,
            usernameVariable: userVariable, passwordVariable: passwordVariable)
        if (location != primary) {
            // A replica whose credential cannot be bound is left out, so that it cannot keep
            // the required copy from being promoted.
            try {
                pipeline.withCredentials([binding]) {}
            } catch (InterruptedException e) {
                throw e
            } catch (Exception e) {
                pipeline.echo("[WARNING] credential '${credentialId}' could not be bound (${e}); " +
                    "${host} holds a replica, so the promotion goes on without it.")
                continue
            }
        }
        // Only a failure of the required copy ends the script.
        def onFailure = "echo \"[WARNING] \$PROMOTE_FAILURE ${host} holds a replica, so the promotion stands.\" >&2"
        if (location == primary) {
            onFailure = "echo \"[ERROR] \$PROMOTE_FAILURE\" >&2; exit 1"
        }
        uploads += """
            if promote_to '${host}' '${repo}' '${credentialId}' '${base}'; then
                echo "[INFO] promoted ${bundleName} and latest.tar.gz on ${host}"
            else
                ${onFailure}
            fi
        """.stripIndent()
        bindings.add(binding)
        // The two variables are left for the agent's shell to expand.
        netrcEntries.add("printf 'machine %s login %s password %s\\n' '${host}' \"\$${userVariable}\" \"\$${passwordVariable}\"")
    }

    // Remote side: no credential anywhere in here, just "read the netrc from
    // stdin". Clean up via trap, not a trailing rm: under `set -e` a failed
    // command exits before the rm and would leave the plaintext netrc on shared
    // scratch until the 7-day retention purge. umask covers the window before
    // the chmod.
    def promote = """
        set -e
        umask 077
        trap 'rm -f "${netrc}" "${response}"' EXIT
        test -f "${bundle}" || { echo "[ERROR] bundle missing: ${bundle}" >&2; exit 1; }
        cat > "${netrc}"
        chmod 600 "${netrc}"
        # http_status CURL_ARGS...: print the final HTTP status of one request (000
        # if no response arrived). -q comes first: it keeps curl from reading a
        # curlrc, which could turn on output that shows the Authorization header.
        # Without -f, curl retries connection errors and transient statuses (408,
        # 429, 5xx) but returns a 401/403 at once. The body goes to a regular
        # file: curl cannot retry a transfer whose output it cannot truncate,
        # such as /dev/null.
        http_status() {
            curl -q -sS --netrc-file "${netrc}" --retry 5 --retry-all-errors --connect-timeout 30 \\
                 -o "${response}" -w '%{http_code}' "\$@" || true
        }
        # upload TARGET PERMISSION: put the bundle at TARGET under PROMOTE_BASE.
        # Returns 1 when the request fails, with the reason in PROMOTE_FAILURE; a
        # 401 or 403 names the credential and PERMISSION, which the request needs.
        upload() {
            local name="\${1%%;*}" status
            status=\$(http_status --speed-time 300 --speed-limit 1024 -T "${bundle}" "\$PROMOTE_BASE/\$1")
            case "\$status" in
                2??) return 0 ;;
                401|403) PROMOTE_FAILURE="\$PROMOTE_HOST rejected the credentials for ${layoutDir}/\$name (HTTP \$status): the Artifactory access token in credential '\$PROMOTE_CREDENTIAL' needs renewal or lacks \$2 permission on \$PROMOTE_REPO." ;;
                *) PROMOTE_FAILURE="The request for ${layoutDir}/\$name on \$PROMOTE_HOST failed (HTTP \$status)." ;;
            esac
            return 1
        }
        # promote_to HOST REPO CREDENTIAL BASE: upload the versioned bundle to the
        # location, then latest.tar.gz, and stop at the first request that fails.
        # Matrix parameters label latest.tar.gz with the ref it now points at, so
        # a consumer can resolve "which bundle is current" with a small metadata
        # GET instead of downloading the bundle to read its manifest. Set in the
        # SAME request as the upload, so the label and the bytes can never
        # disagree -- a separate pointer object would leave a window where they
        # do. Either upload can replace a file, which takes delete permission.
        promote_to() {
            PROMOTE_HOST="\$1" PROMOTE_REPO="\$2" PROMOTE_CREDENTIAL="\$3" PROMOTE_BASE="\$4"
            upload "${bundleName}" "deploy or delete" \\
                && upload "latest.tar.gz;bolt.ref=${BOLT_REF};bolt.branch=${BRANCH};bolt.triple=${TRIPLE}" \\
                          "deploy, annotate, or delete"
        }
    """.stripIndent() + uploads
    def runPromote = bashRemoteScriptFile(pipeline, remote, promote,
        "${localScriptDir}/promote_bundle.sh", "${bundle}.promote.sh")
    pipeline.withCredentials(bindings) {
        // set +x keeps the printf arguments out of the step's trace.
        def feed = "set +x\n{ ${netrcEntries.join('; ')}; } | "
        Utils.exec(pipeline, timeout: false, numRetries: 2, noNVDFEvent: true,
            script: feed + Utils.sshUserCmd(remote, runPromote))
    }
    def latestLink = trtllm_utils.llmArtifactsBrowseUrl(primary, "${promoteDir}/latest.tar.gz")
    pipeline.echo("Promoted. latest = ${latestLink} (bolt.ref=${BOLT_REF})")
}

// ---------------------------------------------------------------------------
// Publish the just-BOLTed build under the CANONICAL name at the input artifactPath,
// mirroring Build.groovy's premerge apply/consume convention: BOLT is the DEFAULT,
// so canonical <tarName> becomes the BOLTed build and the original is preserved as
// unbolted-<tarName>. The merge job (BOLT_APPLY=1) produced the bolted tarball
// natively on the aarch64 cluster node into ${outDir}/bolt-<tarName>.
//
// Runs CLUSTER-SIDE (the frontend reaches Artifactory and the tarballs live on
// scratch). Fails loudly if the bolted tarball is missing, and is idempotent on a
// reused artifactPath: the unbolted- snapshot is skipped if it already exists, so a
// re-run never overwrites the real unbolted with an already-BOLTed canonical.
//
// `location` is the primary location ("aws" or "urm"), which decides the target
// URL and the publisher credential. Credentials use the same stdin-fed netrc
// pattern as promoteBundle(): the secret travels over ssh stdin (read by
// `cat > netrc`), never embedded in the script, so it can't leak via the script
// file, the remote command or `ps`. The script goes to the cluster as a file
// (bashRemoteScriptFile), written first under localScriptDir on the agent.
// ---------------------------------------------------------------------------
def publishBoltedCanonical(pipeline, remote, String boltedLocal, String unboltedLocal, String location, String tarName,
    String localScriptDir)
{
    def artifactBase = trtllm_utils.llmArtifactsUrl(location, ARTIFACT_PATH)
    def host = artifactBase.replaceFirst(/^https?:\/\//, "").tokenize('/').first()
    def credentialId = LLM_ARTIFACTS_LOCATIONS[location].credential
    def repo = LLM_ARTIFACTS_LOCATIONS[location].repo
    def layoutDir = trtllm_utils.llmArtifactsLayoutPath(ARTIFACT_PATH)
    def netrc = "${boltedLocal}.netrc"
    def response = "${boltedLocal}.response"
    def canonicalUrl = "${artifactBase}/${tarName}"
    def unboltedUrl  = "${artifactBase}/unbolted-${tarName}"
    pipeline.echo("Publishing BOLTed build as canonical ${canonicalUrl} (un-BOLTed preserved at ${unboltedUrl})")
    // Remote side carries no secret: it reads the netrc from stdin. Clean up via
    // trap, not a trailing rm, so a failed curl under `set -e` still removes the
    // plaintext netrc; umask covers the window before chmod.
    def publish = """
        set -e
        umask 077
        trap 'rm -f "${netrc}" "${response}"' EXIT
        test -f "${boltedLocal}"   || { echo "[ERROR] bolted tarball missing: ${boltedLocal} (did the merge run with BOLT_APPLY=1?)" >&2; exit 1; }
        test -f "${unboltedLocal}" || { echo "[ERROR] un-BOLTed tarball missing: ${unboltedLocal}" >&2; exit 1; }
        cat > "${netrc}"
        chmod 600 "${netrc}"
        # http_status CURL_ARGS...: print the final HTTP status of one request (000
        # if no response arrived). -q comes first: it keeps curl from reading a
        # curlrc, which could turn on output that shows the Authorization header.
        # Without -f, curl retries connection errors and transient statuses (408,
        # 429, 5xx) but returns a 401/403 at once. The body goes to a regular
        # file: curl cannot retry a transfer whose output it cannot truncate,
        # such as /dev/null.
        http_status() {
            curl -q -sS --netrc-file "${netrc}" --retry 5 --retry-all-errors --connect-timeout 30 \\
                 -o "${response}" -w '%{http_code}' "\$@" || true
        }
        # fail_status NAME STATUS: report the failed request for NAME and exit.
        fail_status() {
            case "\$2" in
                401|403) echo "[ERROR] ${host} rejected the credentials for ${layoutDir}/\$1 (HTTP \$2): the Artifactory access token in credential '${credentialId}' needs renewal or lacks deploy permission on ${repo}." >&2 ;;
                *) echo "[ERROR] request for ${layoutDir}/\$1 on ${host} failed (HTTP \$2)" >&2 ;;
            esac
            exit 1
        }
        # 1) Preserve the un-BOLTed build as unbolted-${tarName}, unless already there.
        #    A PUT-upload, NOT /api/copy: on urm the target repo is virtual, so a
        #    server-side copy returns 409. Idempotent via the existence check: on a
        #    re-run the canonical is ALREADY the BOLTed build, and re-publishing would
        #    otherwise overwrite the real unbolted with a bolted copy. Only a 404
        #    counts as absent: a rejected credential or a failed check stops here.
        status=\$(http_status -I "${unboltedUrl}")
        case "\$status" in
            2??|3??) echo "[INFO] unbolted-${tarName} already exists; skipping upload" ;;
            404)
                echo "[INFO] uploading un-BOLTed tarball -> unbolted-${tarName}"
                status=\$(http_status --speed-time 300 --speed-limit 1024 -T "${unboltedLocal}" "${unboltedUrl}")
                case "\$status" in 2??) ;; *) fail_status "unbolted-${tarName}" "\$status" ;; esac
                ;;
            *) fail_status "unbolted-${tarName}" "\$status" ;;
        esac
        # 2) Overwrite canonical ${tarName} with the BOLTed build (the release name).
        status=\$(http_status --speed-time 300 --speed-limit 1024 -T "${boltedLocal}" "${canonicalUrl}")
        case "\$status" in 2??) ;; *) fail_status "${tarName}" "\$status" ;; esac
    """.stripIndent()
    def runPublish = bashRemoteScriptFile(pipeline, remote, publish,
        "${localScriptDir}/publish_bolted_canonical.sh", "${boltedLocal}.publish.sh")
    pipeline.withCredentials([pipeline.usernamePassword(credentialsId: credentialId,
            usernameVariable: 'ART_USER', passwordVariable: 'ART_PASS')]) {
        // set +x keeps the printf arguments out of the step's trace.
        def feed = "set +x\nprintf 'machine ${host} login %s password %s\\n' \"\$ART_USER\" \"\$ART_PASS\" | "
        Utils.exec(pipeline, timeout: false, numRetries: 2, noNVDFEvent: true,
            script: feed + Utils.sshUserCmd(remote, runPublish))
    }
    pipeline.echo("Published. canonical = ${canonicalUrl}")
}


pipeline {
    agent {
        // Lightweight x86 CPU dispatcher pod; the heavy work runs on SLURM nodes.
        kubernetes createKubernetesPodConfig(AGENT_IMAGE, "amd64")
    }
    // "" default wherever the real default is derived at run time (from targetArch,
    // the resolved partition, or parent env) and so can't be a static value: the
    // resolution chains above handle those, and "" is falsy, so empty == default.
    // gitlabSourceRepoHttpUrl/gitlabCommit are declared because this block REPLACES
    // the job's parameter list on every run, and an undeclared parameter is dropped
    // even when the parent sends it -- so the job config's ${gitlabSourceRepoHttpUrl}
    // SCM URL, which fetches this file, would never resolve. The remaining
    // pass-throughs (artifactCommit, gitlabTargetBranch, boltModelsRoot) are optional
    // and stay undeclared.
    parameters {
        string(
            name: "gitlabSourceRepoHttpUrl",
            defaultValue: "",
            description: "Repo the job config's SCM step clones to read this Jenkinsfile. Passed by the parent, already resolved via its default-llm-repo credential; set explicitly for a standalone run. Left empty here so no repo is hardcoded and the per-instance credential stays authoritative."
        )
        string(
            name: "gitlabCommit",
            defaultValue: "",
            description: "Commit the SCM step checks out, and the boltRef fallback recorded in the bundle manifest. Passed by the parent; empty lets boltRef fall through to \"unknown\"."
        )
        string(
            name: "targetArch",
            defaultValue: "",
            description: "Build triple to profile. Empty -> aarch64-linux-gnu; also selects the boltTarName and slurmPlatform defaults."
        )
        string(
            name: "artifactPath",
            defaultValue: "",
            description: "Artifactory directory holding the input tarball, e.g. sw-tensorrt-generic/llm-artifacts/LLM/main/L0_PostMerge/<build>. Passed by the parent pipeline; set explicitly for a standalone run."
        )
        string(
            name: "dockerImage",
            defaultValue: "",
            description: "Container image the SLURM collect and merge jobs run in; must match targetArch (LLM_SBSA_DOCKER_IMAGE for aarch64). Passed by the parent pipeline."
        )
        string(
            name: "boltRef",
            defaultValue: "",
            description: "Provenance ref recorded in the bundle manifest and versioned bundle name. Empty -> artifactCommit, then gitlabCommit, then \"unknown\"."
        )
        string(
            name: "branch",
            defaultValue: "",
            description: "Branch key of the promote path (.../bolt-profiles/<branch>/<triple>/). Empty -> gitlabTargetBranch, then main."
        )
        string(
            name: "boltTarName",
            defaultValue: "",
            description: "Name of the tarball to profile under artifactPath. Empty -> TensorRT-LLM-GH200.tar.gz for aarch64, TensorRT-LLM.tar.gz for x86_64."
        )
        choice(
            name: "promote",
            choices: ["false", "true"],
            description: "Publish the bundle to the branch-keyed Artifactory path, as a versioned copy and latest.tar.gz. false still builds a bundle, but repoints nothing."
        )
        choice(
            name: "applyProfiles",
            choices: ["true", "false"],
            description: "Re-BOLT the input tarball with the just-generated bundle in the merge job, as a same-commit check that the profiles apply. No extra GPU allocation."
        )
        choice(
            name: "boltPublishCanonical",
            choices: ["false", "true"],
            description: "After merge (requires applyProfiles=true), push the BOLTed build back to the input artifactPath under the canonical name (original preserved as unbolted-<tarball>). Default false; the rollout is turned on in a follow-up change."
        )
        string(
            name: "slurmPlatform",
            defaultValue: "",
            description: "SlurmConfig platform for the collect and merge jobs. Empty -> gb300-flex-oci-jhb for aarch64, unset for x86_64."
        )
        string(
            name: "numNodes",
            defaultValue: "2",
            description: "Legacy single-workload node count. UNUSED by the fan-out, which sizes each allocation from the workload's own config."
        )
        string(
            name: "boltIterMult",
            defaultValue: "",
            description: "Multiplier on each workload's client iterations (num_requests = concurrency * iterations * mult), for a steady-state profile. Empty -> 64."
        )
        string(
            name: "boltHarnessPartition",
            defaultValue: "",
            description: "SLURM partition for the perf-harness collect jobs. Empty -> the partition of the resolved slurmPlatform."
        )
        string(
            name: "boltHarnessMounts",
            defaultValue: "",
            description: "Container bind mounts for the harness. Empty -> the run workspace plus the models root."
        )
        string(
            name: "boltHarnessTimeLimit",
            defaultValue: "",
            description: "SLURM walltime per collect job. Empty -> 04:00:00 (instrumented runs are much slower than uninstrumented ones)."
        )
        string(
            name: "boltMergePartition",
            defaultValue: "",
            description: "SLURM CPU partition for the merge job. The merge is 100% CPU. An empty string maps to the value 'cpu'. Set this if a cluster names its CPU partition differently."
        )
        string(
            name: "globalVars",
            defaultValue: "",
            description: "JSON settings passed by the parent pipeline. This job reads llm_artifacts_primary from it: the location to read the input tarball from first and to publish the BOLTed build to. Empty for a standalone run, which uses this controller's LLM_ARTIFACTS_PRIMARY."
        )
    }
    options {
        skipDefaultCheckout()
        timestamps()
        timeout(time: 8, unit: 'HOURS')
    }
    stages {
        stage("BOLT Profile Generation") {
            steps {
                script {
                    def parentVars = trtllm_utils.updateMapWithJson(this,
                        [(LLM_ARTIFACTS_PRIMARY_KEY): ""], env.globalVars, "globalVars")
                    if (parentVars[LLM_ARTIFACTS_PRIMARY_KEY]) {
                        LLM_ARTIFACTS_PRIMARY_FROM_PARENT = parentVars[LLM_ARTIFACTS_PRIMARY_KEY].toString()
                        echo "Build artifacts: primary location ${llmArtifactsPrimary()}, passed by the parent pipeline"
                    }
                    // The cluster runs jenkins/scripts/fetch_build_artifact.sh from the
                    // run's commit (the branch for a standalone run without one).
                    // checkoutFile needs git, which the pod's default (jnlp) container
                    // has and alpine lacks; the pod's containers share the workspace
                    // volume, so submitProfileGen copies it to the cluster from there.
                    def readHelperDir = "${pwd(tmp: true)}/fetch-build-artifact"
                    trtllm_utils.checkoutFile(LLM_REPO, env.gitlabCommit ?: BRANCH,
                        "jenkins/scripts/fetch_build_artifact.sh", readHelperDir)
                    container('alpine') {
                        def bundle = submitProfileGen(this, "${readHelperDir}/fetch_build_artifact.sh")
                        echo("BOLT profile bundle: ${bundle}")
                    }
                }
            }
        }
    }
}
