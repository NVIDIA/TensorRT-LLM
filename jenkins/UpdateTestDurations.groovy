// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

@Library(['bloom-jenkins-shared-lib@main', 'trtllm-jenkins-shared-lib@main']) _

import com.nvidia.bloom.SlurmConfig

LLM_ROOT = "llm"
// The pipeline's own checkout (the branch this Jenkinsfile was loaded from). The
// duration generator runs from here, so it does not depend on what TARGET_BRANCH
// holds; TARGET_BRANCH (LLM_ROOT) supplies the test lists and receives the results.
SCM_ROOT = "scm"
GENERATE_DURATION_CMD = "python3 ../${SCM_ROOT}/jenkins/scripts/generate_duration.py " +
    "--test-list-dir tests/integration/test_lists/test-db"

UBUNTU_24_04_IMAGE = "artifactory.pdx.nvidia.com/docker-remote/ubuntu:24.04"
TEST_DURATIONS_DIR = "tests/integration/defs/test_durations"
// Fallback duration file read when a cluster has no file of its own.
GENERAL_DURATION_FILE_PATH = "${TEST_DURATIONS_DIR}/.general"
// TODO: Legacy duration file, still generated alongside the per-cluster files and
// .general. File a follow-up PR to stop generating it (and delete it) once the new
// duration files are in use and verified stable.
DURATION_FILE_PATH = "tests/integration/defs/.test_durations"
// Per stage family: the mean of each test's latest passing runs in that family.
STAGE_DURATION_FILE_PATH = "tests/integration/defs/.test_durations_by_stage"
// Target repository the updated duration file is committed straight back into.
TARGET_REPO = "NVIDIA/TensorRT-LLM"

// Returns true when newPath is safe to adopt. On a failed check it warns and marks
// the build UNSTABLE instead of failing the pipeline, and returns false so the
// caller can skip adopting (and auto-committing) the suspect file.
// requireOld=false: a missing oldPath is a new file, which has no baseline to gate on.
// nested: count the entries of every top-level value (the stage file's tests of all families).
// shrinkOnly: gate only on a drop in item count; growth of any size is accepted.
def sanityCheckItemCount(String oldPath, String newPath, boolean requireOld = true, boolean nested = false,
                         boolean shrinkOnly = false, Integer freshCount = null) {
    if (!requireOld && !fileExists(oldPath)) {
        echo "No existing duration file at ${oldPath}; treating as a new file, skipping sanity gate."
        return true
    }
    def count = nested ? "sum(len(v) for v in d.values())" : "len(d)"
    def countItems = { path ->
        sh(script: "python3 -c \"import json; d = json.load(open('${path}')); print(${count})\"",
           returnStdout: true).trim() as Integer
    }
    def oldCount = countItems(oldPath)
    def newCount = freshCount != null ? freshCount : countItems(newPath)
    echo "Duration-file item counts -> old: ${oldCount}, new: ${newCount}"
    if (oldCount == 0) {
        unstable("WARNING: existing duration file ${oldPath} is empty or missing; " +
                 "not adopting ${newPath}.")
        return false
    }
    def delta = shrinkOnly ? (oldCount - newCount) : Math.abs(newCount - oldCount)
    def diffPct = delta * 100.0 / oldCount
    echo "Item-count ${shrinkOnly ? 'shrink' : 'difference'}: ${String.format('%.1f', diffPct)}%"
    if (diffPct >= 50.0) {
        unstable("WARNING: item-count ${shrinkOnly ? 'shrink' : 'difference'} ${String.format('%.1f', diffPct)}% " +
                 ">= 50% for ${newPath}; not auto-committing it. Download the archived " +
                 "new_test_durations.json, review, and upload manually.")
        return false
    }
    return true
}

def createKubernetesPodConfig(image, arch = "amd64")
{
    def jnlpImageName = arch == "arm64" ?
        "custom_jnlp_images_arm_linux:jdk17" :
        "custom_jnlp_images_amd_linux:jdk17-java4shell-fix"
    def jnlpImage = "artifactory.pdx.nvidia.com/sw-ipp-blossom-sre-docker-local/lambda/${jnlpImageName}"

    def podConfig = [
        cloud: "kubernetes-cpu",
        namespace: "sw-tensorrt",
        yaml: """
            apiVersion: v1
            kind: Pod
            spec:
                nodeSelector:
                  nvidia.com/node_type: builder
                  kubernetes.io/os: linux
                containers:
                  - name: trt-llm
                    image: ${image}
                    command: ['cat']
                    volumeMounts:
                    - name: sw-tensorrt-pvc
                      mountPath: "/mnt/sw-tensorrt-pvc"
                      readOnly: false
                    tty: true
                    resources:
                      requests:
                        cpu: 2
                        memory: 5Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: 2
                        memory: 5Gi
                        ephemeral-storage: 25Gi
                    imagePullPolicy: Always
                  - name: jnlp
                    image: ${jnlpImage}
                    args: ['\$(JENKINS_SECRET)', '\$(JENKINS_NAME)']
                    resources:
                      requests:
                        cpu: '1'
                        memory: 4Gi
                        ephemeral-storage: 25Gi
                      limits:
                        cpu: '1'
                        memory: 4Gi
                        ephemeral-storage: 25Gi
                qosClass: Guaranteed
                volumes:
                - name: sw-tensorrt-pvc
                  persistentVolumeClaim:
                    claimName: sw-tensorrt-pvc
        """.stripIndent(),
    ]

    return ciNodePolicy.apply(podConfig, [pipeline: "UpdateTestDurations"])
}

pipeline {
    agent {
        kubernetes createKubernetesPodConfig(UBUNTU_24_04_IMAGE)
    }
    options {
        timestamps()
        timeout(time: 2, unit: 'HOURS')
        disableConcurrentBuilds(abortPrevious: true)
    }
    parameters {
        string(
            name: 'DAYS',
            defaultValue: '7',
            description: 'Number of days to look back in OpenSearch for test durations (e.g. 3, 7, 14). ')
        string(
            name: 'SOURCE_REPO',
            defaultValue: 'NVIDIA/TensorRT-LLM',
            description: 'GitHub repo to checkout scripts from (e.g. EmmaQiaoCh/TensorRT-LLM for testing).')
        string(
            name: 'TARGET_BRANCH',
            defaultValue: 'main',
            description: 'Branch of the target repo to commit the updated duration file to.')
        booleanParam(
            name: 'DRY_RUN',
            defaultValue: false,
            description: 'When true, generate the duration file but skip the commit/push.')
    }
    environment {
        OPEN_SEARCH_DB_BASE_URL = credentials('open_search_db_base_url')
    }
    stages {
        stage('Setup') {
            steps {
                container('trt-llm') {
                    script {
                        if (!(params.DAYS ==~ /^[1-9][0-9]*$/)) {
                            error("DAYS parameter must be a positive integer (got: '${params.DAYS}').")
                        }
                        if (!(params.SOURCE_REPO ==~ /^[a-zA-Z0-9\/_.-]+$/)) {
                            error("Invalid SOURCE_REPO: '${params.SOURCE_REPO}'. Must match [a-zA-Z0-9/_.-]+.")
                        }
                        if (!(params.TARGET_BRANCH ==~ /^[a-zA-Z0-9\/_.-]+$/)) {
                            error("Invalid TARGET_BRANCH: '${params.TARGET_BRANCH}'. Must match [a-zA-Z0-9/_.-]+.")
                        }
                    }
                    sh """
                        apt-get update -qq && \
                        apt-get install -y -qq git python3-pip curl && \
                        pip3 install --quiet --break-system-packages 'requests>=2.32.4,<3' 'pyyaml>=6.0.1,<6.0.3'
                    """
                }
            }
        } // stage Setup

        stage('Checkout') {
            steps {
                container('trt-llm') {
                    script {
                        def sourceRepo = "https://github.com/${params.SOURCE_REPO}.git"
                        // Initialize submodules for older arbitrary refs; this is a no-op after their removal.
                        trtllm_utils.checkoutSource(sourceRepo, params.TARGET_BRANCH, LLM_ROOT, true, false)
                    }
                    dir(SCM_ROOT) {
                        checkout scm
                    }
                }
            }
        } // stage Checkout

        stage('Generate Duration File') {
            steps {
                container('trt-llm') {
                    script {
                        def generationLog = sh(returnStdout: true, script: """
                        cd ${LLM_ROOT}
                        ${GENERATE_DURATION_CMD} \
                            --days ${params.DAYS} \
                            --duration-file new_test_durations.json \
                            --stage-durations-file new_stage_test_durations.json
                        echo "Generated file size: \$(wc -l < new_test_durations.json) lines"
                        echo "Sample output (first 5 lines):"
                        head -5 new_test_durations.json
                        echo "Generated stage file size: \$(wc -l < new_stage_test_durations.json) lines"

                        """)
                        echo generationLog
                        def counts = generationLog.readLines().findAll {
                            it.startsWith('  Fresh duration entries : ')
                        }
                        if (counts.size() != 1 || !(counts[0].split(':', 2)[1].trim() ==~ /\d+/)) {
                            error('Missing or invalid fresh duration count')
                        }
                        env.FRESH_DURATION_COUNT = counts[0].split(':', 2)[1].trim()
                    }

                    // Always archive the freshly generated file so the user can download
                    // it and upload manually if the job later refuses to auto-commit.
                    archiveArtifacts(
                        artifacts: "${LLM_ROOT}/new_test_durations.json",
                        fingerprint: true)
                    // A failed per-stage query leaves no stage file; the shared file still updates.
                    archiveArtifacts(
                        artifacts: "${LLM_ROOT}/new_stage_test_durations.json",
                        allowEmptyArchive: true,
                        fingerprint: true)

                    // Sanity gate for DRY_RUN only: fetch TARGET_REPO baseline via HTTP
                    // (no credentials available here) and fail early if the generated file
                    // diverges too much. For non-dry-runs the gate runs after the git reset
                    // in 'Commit and Push', where the baseline comes from the authoritative
                    // TARGET_REPO workspace rather than a separate HTTP fetch.
                    script {
                        if (params.DRY_RUN) {
                            sh """
                                curl -sSf "https://raw.githubusercontent.com/${TARGET_REPO}/${params.TARGET_BRANCH}/${DURATION_FILE_PATH}" \
                                    -o ${LLM_ROOT}/target_test_durations.json
                            """
                            sanityCheckItemCount(
                                "${LLM_ROOT}/target_test_durations.json",
                                "${LLM_ROOT}/new_test_durations.json",
                                true, false, false, env.FRESH_DURATION_COUNT.toInteger())
                            def stageBaseline = sh(
                                script: """curl -sSf "https://raw.githubusercontent.com/${TARGET_REPO}/${params.TARGET_BRANCH}/${STAGE_DURATION_FILE_PATH}" \
                                    -o ${LLM_ROOT}/target_stage_test_durations.json""",
                                returnStatus: true)
                            if (stageBaseline == 0 && fileExists("${LLM_ROOT}/new_stage_test_durations.json")) {
                                sanityCheckItemCount(
                                    "${LLM_ROOT}/target_stage_test_durations.json",
                                    "${LLM_ROOT}/new_stage_test_durations.json",
                                    true,
                                    true)
                            }
                        }
                    }
                }
            }
        } // stage Generate Duration File

        stage('Generate Per-Cluster Duration Files') {
            steps {
                container('trt-llm') {
                    script {
                        for (clusterName in SlurmConfig.activeClusterNames()) {
                            def clusterKey = clusterName.replaceAll('[^a-zA-Z0-9]', '_')
                            def outFile = "new_test_durations_${clusterKey}.json"
                            def exitCode = sh(returnStatus: true, script: """
                                cd ${LLM_ROOT}
                                rm -f ${outFile}
                                ${GENERATE_DURATION_CMD} \
                                    --days ${params.DAYS} \
                                    --cluster ${clusterName} \
                                    --duration-file ${outFile}
                            """)
                            if (exitCode != 0) {
                                sh "rm -f ${LLM_ROOT}/${outFile}"
                                unstable("Per-cluster duration query for '${clusterName}' failed " +
                                    "(exit ${exitCode}); skipping this cluster.")
                                continue
                            }
                            // generate_duration.py skips writing the file entirely when
                            // OpenSearch has no records for the cluster (i.e. it's not
                            // currently in use), or too few remain after filtering against
                            // the test-db lists; nothing to archive or commit for those.
                            if (fileExists("${LLM_ROOT}/${outFile}")) {
                                archiveArtifacts(artifacts: "${LLM_ROOT}/${outFile}", fingerprint: true)
                            } else {
                                echo "No records for cluster '${clusterName}'; skipping."
                            }
                        }
                    }
                }
            }
        } // stage Generate Per-Cluster Duration Files

        stage('Commit and Push') {
            when {
                expression { !params.DRY_RUN }
            }
            steps {
                container('trt-llm') {
                    script {
                        sh """
                            cd ${LLM_ROOT}
                            git config --global --add safe.directory \$(pwd)
                            git config user.email "90828364+tensorrt-cicd@users.noreply.github.com"
                            git config user.name "TensorRT LLM"
                        """

                        withCredentials([usernamePassword(
                            credentialsId: 'github-cred-trtllm-ci',
                            usernameVariable: 'NOT_IN_USE',
                            passwordVariable: 'GITHUB_API_TOKEN')]) {
                            // Use the token directly in the URL (shell variable, not Groovy interpolation)
                            // to avoid persisting credentials to .git/config via git remote set-url.
                            int maxRetries = 3
                            for (int attempt = 1; attempt <= maxRetries; attempt++) {
                                if (attempt > 1) {
                                    echo "Push rejected; retrying (attempt ${attempt}/${maxRetries})..."
                                    sleep(15)
                                }

                                // Fetch and reset to the latest remote HEAD before applying the
                                // generated file, so concurrent pushes don't cause conflicts.
                                sh """
                                    cd ${LLM_ROOT}
                                    git fetch "https://svc_tensorrt:\${GITHUB_API_TOKEN}@github.com/${TARGET_REPO}.git" ${params.TARGET_BRANCH}
                                    git reset --hard FETCH_HEAD
                                """

                                // Only paths actually written below are staged: `git add` fails on
                                // a missing path (e.g. .general absent on the target branch while
                                // the shared update is skipped), which would also block the
                                // per-cluster updates.
                                def trackedPaths = []

                                // Sanity gate against the authoritative TARGET_REPO baseline
                                // (post-reset workspace, not SOURCE_REPO or a separate HTTP fetch).
                                if (sanityCheckItemCount(
                                        "${LLM_ROOT}/${DURATION_FILE_PATH}",
                                        "${LLM_ROOT}/new_test_durations.json",
                                        true, false, false, env.FRESH_DURATION_COUNT.toInteger())) {
                                    sh "mkdir -p \$(dirname ${LLM_ROOT}/${DURATION_FILE_PATH}) && cp ${LLM_ROOT}/new_test_durations.json ${LLM_ROOT}/${DURATION_FILE_PATH}"
                                    sh "mkdir -p \$(dirname ${LLM_ROOT}/${GENERAL_DURATION_FILE_PATH}) && cp ${LLM_ROOT}/new_test_durations.json ${LLM_ROOT}/${GENERAL_DURATION_FILE_PATH}"
                                    trackedPaths << DURATION_FILE_PATH
                                    trackedPaths << GENERAL_DURATION_FILE_PATH
                                }

                                // Per-stage-family file: written only when its query succeeded
                                // (a failed one leaves no file and the stages keep the old one).
                                if (fileExists("${LLM_ROOT}/new_stage_test_durations.json") &&
                                        sanityCheckItemCount(
                                            "${LLM_ROOT}/${STAGE_DURATION_FILE_PATH}",
                                            "${LLM_ROOT}/new_stage_test_durations.json",
                                            false,
                                            true)) {
                                    sh "cp ${LLM_ROOT}/new_stage_test_durations.json ${LLM_ROOT}/${STAGE_DURATION_FILE_PATH}"
                                    trackedPaths << STAGE_DURATION_FILE_PATH
                                }

                                // Same reset-then-overlay treatment for each per-cluster file that
                                // was generated (clusters with no OpenSearch records were skipped
                                // upstream, so there's nothing to copy for those). The gate is
                                // shrink-only: a first file may cover a partial week and must be
                                // able to grow later without a manual upload.
                                for (clusterName in SlurmConfig.activeClusterNames()) {
                                    def clusterKey = clusterName.replaceAll('[^a-zA-Z0-9]', '_')
                                    def newFile = "new_test_durations_${clusterKey}.json"
                                    def clusterDurationPath = "${TEST_DURATIONS_DIR}/.${clusterKey}"
                                    if (!fileExists("${LLM_ROOT}/${newFile}")) {
                                        continue
                                    }
                                    if (!sanityCheckItemCount(
                                            "${LLM_ROOT}/${clusterDurationPath}",
                                            "${LLM_ROOT}/${newFile}",
                                            false,
                                            false,
                                            true)) {
                                        continue
                                    }
                                    sh "mkdir -p \$(dirname ${LLM_ROOT}/${clusterDurationPath}) && cp ${LLM_ROOT}/${newFile} ${LLM_ROOT}/${clusterDurationPath}"
                                    trackedPaths << clusterDurationPath
                                }

                                if (trackedPaths.isEmpty()) {
                                    echo "No duration file passed its sanity gate; nothing to push."
                                    return
                                }

                                // Stage before diffing: `git diff --name-only` only compares
                                // tracked paths against HEAD and misses untracked files, so a
                                // brand-new per-cluster file (no prior baseline) would otherwise
                                // be invisible and the pipeline would skip committing it.
                                sh "cd ${LLM_ROOT} && git add ${trackedPaths.join(' ')}"

                                def changeCount = sh(
                                    script: "cd ${LLM_ROOT} && git diff --cached --name-only -- ${trackedPaths.join(' ')} | wc -l",
                                    returnStdout: true).trim()
                                echo "Changed duration-file count: ${changeCount}"
                                if (changeCount == "0") {
                                    echo "Duration files already up to date on ${params.TARGET_BRANCH}; nothing to push."
                                    return
                                }

                                sh """
                                    cd ${LLM_ROOT}
                                    git commit -s -m "[None][infra] Auto-update test durations from OpenSearch (last ${params.DAYS} days)"
                                """

                                try {
                                    sh """
                                        cd ${LLM_ROOT}
                                        git push "https://svc_tensorrt:\${GITHUB_API_TOKEN}@github.com/${TARGET_REPO}.git" HEAD:${params.TARGET_BRANCH}
                                    """
                                    break  // push succeeded
                                } catch (Exception pushErr) {
                                    echo "Push attempt ${attempt} failed: ${pushErr.getMessage()}"
                                    if (attempt == maxRetries) { throw pushErr }
                                    // Roll back the local commit so the next retry can re-apply cleanly.
                                    sh "cd ${LLM_ROOT} && git reset HEAD~1"
                                }
                            }
                        }
                    }
                }
            }
        } // stage Commit and Push
    } // stages
} // pipeline
