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

@Library(['trtllm-jenkins-shared-lib@main']) _
import groovy.json.JsonSlurperClassic

PLC_CPU_IMAGE = "artifactory.pdx.nvidia.com/docker-remote/ubuntu:24.04"
PLC_PREAPPROVE_IMAGE = "artifactory.pdx.nvidia.com/docker-remote/python:3.12-slim"
PLC_JNLP_IMAGE = "artifactory.pdx.nvidia.com/sw-ipp-blossom-sre-docker-local/lambda/custom_jnlp_images_amd_linux:jdk17-java4shell-fix"

def buildKubernetesPodConfig(List<String> containerYamls)
{
    def targetCloud = "kubernetes-cpu"
    def selectors = """
                  nvidia.com/node_type: builder
                  kubernetes.io/os: linux"""
    def indentedLines = []
    for (int i = 0; i < containerYamls.size(); i++) {
        def lines = containerYamls[i].trim().readLines()
        for (int j = 0; j < lines.size(); j++) {
            indentedLines << "                  ${lines[j]}"
        }
    }
    def indentedContainers = indentedLines.join("\n")
    def podConfig = [
        cloud: targetCloud,
        namespace: "sw-tensorrt",
        yaml: """\
            apiVersion: v1
            kind: Pod
            spec:
                nodeSelector: ${selectors}
                imagePullSecrets:
                  - name: svc-tensorrt.gitlab-registry
                  - name: trtllm-artifactory
                containers:
${indentedContainers}
                qosClass: Guaranteed
        """.stripIndent(),
    ]
    return ciNodePolicy.apply(podConfig, [pipeline: "TensorRT_LLM_PLC"])
}

def createScanPodConfig(scanParams = params)
{
    // Scan pod is released before Manual License Review; 4h covers Prepare setup (30m) + image lookup (30m) + Scan (120m).
    def scannerSleepSeconds = '14400'
    def enableSourceScan = (scanParams?.runSourceCodeScanning != null) ? scanParams.runSourceCodeScanning : true
    def enableContainerOss = (scanParams?.runContainerOssScanning != null) ? scanParams.runContainerOssScanning : true
    def enableContainerMalware = (scanParams?.runContainerMalwareScanning != null) ? scanParams.runContainerMalwareScanning : false
    def enableSonarQube = (scanParams?.runSonarQube != null) ? scanParams.runSonarQube : true

    def containerYamls = [
        """\
        - name: cpu
          image: ${PLC_CPU_IMAGE}
          command: ['cat']
          tty: true
          resources:
            requests:
              cpu: '1'
              memory: 5Gi
              ephemeral-storage: 200Gi
            limits:
              cpu: '1'
              memory: 5Gi
              ephemeral-storage: 200Gi
          imagePullPolicy: Always
        """.stripIndent(),
        """\
        - name: jnlp
          image: ${PLC_JNLP_IMAGE}
          args: ['\$(JENKINS_SECRET)', '\$(JENKINS_NAME)']
          resources:
            requests:
              cpu: '2'
              memory: 4Gi
              ephemeral-storage: 25Gi
            limits:
              cpu: '2'
              memory: 4Gi
              ephemeral-storage: 25Gi
        """.stripIndent(),
    ]
    if (enableSonarQube) {
        containerYamls << """\
        - name: sonarqube
          image: ${PLC_CPU_IMAGE}
          command: ['cat']
          tty: true
          resources:
            requests:
              cpu: '1'
              memory: 12Gi
              ephemeral-storage: 200Gi
            limits:
              cpu: '1'
              memory: 12Gi
              ephemeral-storage: 200Gi
          imagePullPolicy: Always
        """.stripIndent()
    }
    if (enableContainerMalware) {
        containerYamls << """\
        - name: pulse-malware-scanner
          image: gitlab-master.nvidia.com:5005/pstooling/pulse-group/pulse-malware-scanner-cli:stable
          command: ['sleep', '${scannerSleepSeconds}']
          tty: true
          resources:
            requests:
              cpu: '1'
              memory: 2Gi
              ephemeral-storage: 200Gi
            limits:
              cpu: '1'
              memory: 2Gi
              ephemeral-storage: 200Gi
          imagePullPolicy: Always
          securityContext:
            runAsUser: 0
            runAsGroup: 0
        """.stripIndent()
    }
    if (enableContainerOss) {
        containerYamls << """\
        - name: pulse-container-scanner
          image: gitlab-master.nvidia.com:5005/pstooling/pulse-group/pulse-container-scanner:stable
          command: ['sleep', '${scannerSleepSeconds}']
          tty: true
          resources:
            requests:
              cpu: '2'
              memory: 16Gi
              ephemeral-storage: 200Gi
            limits:
              cpu: '2'
              memory: 16Gi
              ephemeral-storage: 200Gi
          imagePullPolicy: Always
          securityContext:
            runAsUser: 0
            runAsGroup: 0
        """.stripIndent()
    }
    if (enableSourceScan) {
        containerYamls << """\
        - name: pulse-oss-scanner
          image: gitlab-master.nvidia.com:5005/pstooling/pulse-group/pulse-open-source-scanner/pulse-oss-cli:stable
          command: ['sleep', '${scannerSleepSeconds}']
          tty: true
          resources:
            requests:
              cpu: '1'
              memory: 5Gi
              ephemeral-storage: 200Gi
            limits:
              cpu: '1'
              memory: 5Gi
              ephemeral-storage: 200Gi
          imagePullPolicy: Always
          securityContext:
            runAsUser: 0
            runAsGroup: 0
        """.stripIndent()
    }
    return buildKubernetesPodConfig(containerYamls)
}

def createPreapprovePodConfig()
{
    def containerYamls = [
        """\
        - name: cpu
          image: ${PLC_PREAPPROVE_IMAGE}
          command: ['cat']
          tty: true
          resources:
            requests:
              cpu: '1'
              memory: 2Gi
              ephemeral-storage: 10Gi
            limits:
              cpu: '1'
              memory: 2Gi
              ephemeral-storage: 10Gi
          imagePullPolicy: Always
        """.stripIndent(),
        """\
        - name: jnlp
          image: ${PLC_JNLP_IMAGE}
          args: ['\$(JENKINS_SECRET)', '\$(JENKINS_NAME)']
          resources:
            requests:
              cpu: '1'
              memory: 2Gi
              ephemeral-storage: 10Gi
            limits:
              cpu: '1'
              memory: 2Gi
              ephemeral-storage: 10Gi
        """.stripIndent(),
    ]
    return buildKubernetesPodConfig(containerYamls)
}

boolean isValidGithubUser(String owner) {
    def pattern = ~/^(?!-)(?!.*--)[A-Za-z0-9-]{1,39}(?<!-)$/
    return owner ==~ pattern
}

def getLLMRepo () {
    def LLM_REPO = "https://github.com/NVIDIA/TensorRT-LLM.git"
    if (params.repoUrlKey == "tensorrt_llm_internal") {
        withCredentials([string(credentialsId: 'default-llm-repo', variable: 'DEFAULT_LLM_REPO')]) {
            LLM_REPO = DEFAULT_LLM_REPO
        }
    }
    if (params.repoUrlKey == "tensorrt_llm_github_sync") {
        withCredentials([string(credentialsId: 'github-llm-repo-sync', variable: 'GITHUB_LLM_REPO_SYNC')]) {
            LLM_REPO = GITHUB_LLM_REPO_SYNC
        }
    }
    if (params.repoUrlKey == "github_fork") {
        if (!isValidGithubUser(params.forkOwner)) {
            throw new Exception("Invalid fork owner provided")
        }
        LLM_REPO = "https://github.com/${params.forkOwner}/TensorRT-LLM.git"
    }
    return LLM_REPO
}

def installTools() {
    sh "apt update"
    sh "apt install -y git git-lfs openjdk-17-jdk python3-dev python3-venv curl zip unzip wget jq"
}

boolean isCommitId(String ref) {
    return ref ==~ /^[0-9a-f]{7,40}$/
}

def validateRef() {
    def ref = params.ref
    // Basic sanity check before shell execution
    if (ref.contains("'") || ref.contains('"') || ref.contains('$') || ref.contains('`')) {
        error("Invalid characters in ref: '${ref}'")
    }
    if (isCommitId(ref)) {
        echo "Detected commit SHA: ${ref}"
    } else {
        container("cpu") {
            def rc = sh(script: "git check-ref-format --branch '${ref}'", returnStatus: true)
            if (rc != 0) {
                error("Invalid branch name: '${ref}'")
            }
        }
    }
}

def savePipelineScripts() {
    // Capture the pipeline's own version of the scan scripts before the workspace
    // is overwritten by checkoutSource() with params.ref. This ensures the script
    // logic always matches the Groovy that is actually running.
    trtllm_utils.setupGitMirror()
    checkout scm
    sh "cp -r jenkins/scripts/pulse_in_pipeline_scanning /tmp/pulse_in_pipeline_scanning"
    sh "cp scripts/generate_lock_file.py /tmp/generate_lock_file.py"
    sh "cp jenkins/scripts/get_image_key_to_tag.py /tmp/get_image_key_to_tag.py"
    // get_image_key_to_tag.py reads through the fetch_build_artifact.sh beside it.
    sh "cp jenkins/scripts/fetch_build_artifact.sh /tmp/fetch_build_artifact.sh"
}

def checkoutSource ()
{
    trtllm_utils.setupGitMirror()
    def LLM_REPO = getLLMRepo()
    sh "git config --global --add safe.directory ${env.WORKSPACE}"
    def ref = params.ref
    trtllm_utils.checkoutSource(LLM_REPO, ref, env.WORKSPACE, true, true)
}

def getPulseToken(serviceId, scopes) {
    def maxRetries = 3
    def retryDelaySec = 10
    def token
    //Configure credential 'starfleet-client-id' under Jenkins Credential Manager
    withCredentials([usernamePassword(
        credentialsId: "NSPECT_CLIENT-prod",
        usernameVariable: 'SF_CLIENT_ID',
        passwordVariable: 'SF_CLIENT_SECRET'
    )]) {
        for (int attempt = 1; attempt <= maxRetries; attempt++) {
            try {
                // Do not save AUTH_HEADER to a groovy variable since that
                // will expose the auth_header without being masked
                token = sh(script: """
                    AUTH_HEADER=\$(echo -n \$SF_CLIENT_ID:\$SF_CLIENT_SECRET | base64 -w0)
                    curl -s --request POST --header "Authorization: Basic \$AUTH_HEADER" --header "Content-Type: application/x-www-form-urlencoded" "https://${serviceId}.ssa.nvidia.com/token?grant_type=client_credentials&scope=${scopes}" | jq ".access_token" |  tr -d '"'
                """, returnStdout: true).trim()
            } catch (Exception e) {
                echo "getPulseToken attempt ${attempt}/${maxRetries} failed: ${e.getMessage()}"
                token = ""
            }
            if (token && token != "null") {
                break
            }
            if (attempt < maxRetries) {
                echo "getPulseToken returned an empty token (attempt ${attempt}/${maxRetries}), retrying in ${retryDelaySec}s..."
                sleep(retryDelaySec)
            }
        }
    }
    if (!token || token == "null") {
        error("getPulseToken failed to obtain a valid token after ${maxRetries} attempts")
    }
    return token
}

def generateLockFiles(llmRepo, ref)
{
    container("cpu") {
        sh "python3 --version"
        sh "curl -sSL https://install.python-poetry.org | python3 -"
        sh "/root/.local/bin/poetry -h"
        sh "git config --global --add safe.directory ${env.WORKSPACE}"
        sh "git config --global user.email \"90828364+tensorrt-cicd@users.noreply.github.com\""
        sh "git config --global user.name \"TensorRT LLM\""
        sh "export PATH=\"/root/.local/bin:\$PATH\" && python3 /tmp/generate_lock_file.py"
        def count = sh(script: "git status --porcelain security_scanning/ | wc -l", returnStdout: true).trim()
        echo "Changed/untracked file count: ${count}"
        if (count == "0") {
            echo "No update that needs to be checked in"
        } else if (isCommitId(ref)) {
            echo "Running from specific commit '${ref}', skipping lock file push to branch"
        } else if (params.repoUrlKey == "github_fork") {
            echo "Running against a fork repo, skipping lock file push to branch"
        } else if (params.scanMode == 'release') {
            echo "Running in release mode, skipping lock file push to branch"
        } else {
            sh "git status"
            sh "git add security_scanning/"
            sh "git commit -s -m \"[None][infra] Check in most recent lock file from nightly pipeline\""
            withCredentials([
                string(credentialsId: 'svc_tensorrt_gitlab_api_token_no_username_as_string', variable: 'GITLAB_API_TOKEN'),
                usernamePassword(
                    credentialsId: 'github-cred-trtllm-ci',
                    usernameVariable: 'NOT_IN_USE',
                    passwordVariable: 'GITHUB_API_TOKEN'
                )
            ]) {
                def authedUrl
                if (params.repoUrlKey == "tensorrt_llm_internal") {
                    authedUrl = llmRepo.replaceFirst('https://', "https://svc_tensorrt:${GITLAB_API_TOKEN}@")
                } else {
                    authedUrl = llmRepo.replaceFirst('https://', "https://svc_tensorrt:${GITHUB_API_TOKEN}@")
                }
                sh "git remote set-url origin ${authedUrl}"
                sh "git fetch origin ${ref}"
                sh "git status"
                sh "git rebase origin/${ref}"
                // setupGitMirror() installs a global read-only Authorization header for github.com,
                // which would override the push credentials embedded in authedUrl. Reset it.
                sh "git -c http.https://github.com/.extraheader= push origin HEAD:${ref}"
            }
        }
    }
}

def sonarScan()
{
    container("sonarqube") {
        // This container is a bare ubuntu image; the tools installed by installTools()
        // live in the "cpu" container's filesystem, not here.
        sh "apt update"
        sh "apt install -y --no-install-recommends git wget unzip openjdk-17-jre-headless ca-certificates"
        sh "git config --global --add safe.directory ${env.WORKSPACE}"
        def sonarScannerCliVer = "8.0.0.6341"
        // Expected SHA-256 of the scanner zip; update it together with sonarScannerCliVer.
        def sonarScannerCliSha256 = "c55773294e951dcba23ebe7084616f33721b0ce0d199401c7e07d3a6cdfafdb1"
        sh "wget https://artifactory.pdx.nvidia.com/artifactory/maven-central-remote/org/sonarsource/scanner/cli/sonar-scanner-cli/${sonarScannerCliVer}/sonar-scanner-cli-${sonarScannerCliVer}.zip"
        sh "echo '${sonarScannerCliSha256}  sonar-scanner-cli-${sonarScannerCliVer}.zip' | sha256sum -c -"
        sh "unzip sonar-scanner-cli-${sonarScannerCliVer}.zip"
        sh "mv sonar-scanner-${sonarScannerCliVer} ../sonar-scanner"
        sh "rm sonar-scanner-cli-${sonarScannerCliVer}.zip"
        withSonarQubeEnv() {
            def excludedExtensions = [
                // Images and documents
                "png", "jpg", "jpeg", "gif", "ico", "svg", "pdf", "xlsx",
                // Archives and packages
                "zst", "xz", "txz", "tar", "gz", "zip", "whl",
                // Compiled files, model data, and media
                "lock", "cubin", "a", "so", "o", "mp4", "avi",
                "npy", "pt", "safetensors", "bin",
            ]

            def excludedPaths = [
                // Build artifacts and metadata
                "cpp/build/**",
                "**/cubin/**",
                "**/*.egg-info/**",
                "ATTRIBUTIONS-*.md",

                // Dependencies and documentation
                "3rdparty/**",
                "docs/**",
                "security_scanning/**",
                "triton_kernels/**",

                // Tests and benchmarks
                ".github/**",
                "jenkins/**",
                "tests/**",
                "cpp/tests/**",
                "cpp/micro_benchmarks/**",
                "cpp/kernels/**/test/**",
                "triton_backend/**/tests/**",

                // Examples and tooling
                "examples/**",
                "scripts/**",
                "agent-flow/**",
                ".claude/**",

                // Generated and experimental Python code
                "tensorrt_llm/_torch/cute_dsl_kernels/**",
                "tensorrt_llm/_torch/modeling_v2/**",
                "tensorrt_llm/grpc/openengine/_generated/**",
                "**/*_pb2*.py",

                // GPU kernel DSL code (CuTe DSL / tcgen05 / Triton). Very large, branch-heavy
                // functions make the Python analyzer's data-flow rules take tens of minutes
                // per file. Re-include these in a nightly full scan if coverage is required.
                "tensorrt_llm/_torch/kernels/**",
                "tensorrt_llm/_torch/moe/kernels/**",
                "tensorrt_llm/_torch/attention/kernels/**",
                "tensorrt_llm/_torch/attention/backends/fp4_mla/**",

                // Generated or vendored C++ kernels
                "cpp/kernels/fmha_v2/**",
                "cpp/kernels/xqa/**",
                "cpp/tensorrt_llm/deep_gemm/**",
                "cpp/tensorrt_llm/cutlass_extensions/**",
                "cpp/tensorrt_llm/kernels/trtllmGenKernels/**",
                "cpp/tensorrt_llm/kernels/internal_cutlass_kernels/**",
                "cpp/tensorrt_llm/kernels/cutlass_kernels/**",
                "cpp/tensorrt_llm/kernels/flashMLA/**",
                "cpp/tensorrt_llm/kernels/moe/cutlass/**",
            ]

            def sonarExclusions = (
                excludedExtensions.collect { "**/*.${it}" } + excludedPaths
            ).join(",")
            sh "../sonar-scanner/bin/sonar-scanner -Dsonar.projectKey=GPUSW_TensorRT-LLM-Team_TensorRT-LLM_tensorrt-llm -Dsonar.sources=. -Dsonar.branch.name=${params.ref} -Dsonar.sourceEncoding=UTF-8 -Dsonar.cfamily.symbolicExecution.automaticShallowModeThreshold=70 -Dsonar.exclusions=${sonarExclusions}"
        }
    }
}

def pulseScanSourceCode(llmRepo, ref) {
    container("pulse-oss-scanner") {
        sh "apt install jq curl"
        def token = getPulseToken("4ubglassowmtsi7ogqwarmut7msn1q5ynts62fwnr1i", "verify:nspectid%20sourcecode:blackduck%20update:report")
        if (!token) {
            throw new Exception("Invalid token get")
        }
        def versionMatcher = ref =~ /^release\/(\d+\.\d+)$/
        def version = versionMatcher ? "${versionMatcher[0][1]}.0" : ref
        withEnv([
            "PULSE_NSPECT_ID=NSPECT-95LK-6FZF",
            "PULSE_BEARER_TOKEN=${token}",
            "PULSE_REPO_URL=${llmRepo}",
            "PULSE_SCAN_PROJECT=TRT-LLM",
            "PULSE_SCAN_PROJECT_VERSION=${version}",
            "PULSE_SCAN_VULNERABILITY_REPORT=nspect_scan_report.json",
            "PULSE_SCAN_OVERRIDE=false"
        ]) {
            trtllm_utils.llmRetry(3, "pulse scan source code", {
                sh 'pulse scan --no-fail --exclude-detectors PIP,SETUPTOOLS --sbom .'
            })
        }
    }
    container("cpu") {
        def outputDir = "scan_report/source_code"
        sh "mkdir -p ${outputDir}"
        sh """
            sbom_zip=\$(find . -maxdepth 2 -name 'sbom*.zip' | head -1)
            if [ -n "\$sbom_zip" ]; then
                unzip -p "\$sbom_zip" "*.json" > ${outputDir}/sbom.json
            else
                echo "WARNING: sbom.zip not found; listing workspace for diagnostics:"
            fi
        """
        sh "mv nspect_scan_report.json ${outputDir}/vulns.json"
    }
}
def getImageScriptArgs() {
    // Validate and shell-quote the arguments passed to get_image_key_to_tag.py
    def pipelineName = params.postMergePipelineName?.trim()
    def buildNumber = params.postMergeBuildNumber?.trim()
    if (pipelineName && buildNumber) {
        if (!(pipelineName ==~ /^[A-Za-z0-9_.\-\/]+$/) || pipelineName.contains("..")) {
            error("Invalid postMergePipelineName: '${pipelineName}'")
        }
        if (!(buildNumber ==~ /^[0-9]+$/)) {
            error("Invalid postMergeBuildNumber (must be an integer): '${buildNumber}'")
        }
        return "'${pipelineName}' '${buildNumber}'"
    }
    if (pipelineName || buildNumber) {
        error("postMergePipelineName and postMergeBuildNumber must be set together")
    }
    def branch = params.ref?.trim()
    if (!branch || !(branch ==~ /^[A-Za-z0-9_.\-\/]+$/) || branch.contains("..")) {
        error("Invalid ref for image lookup: '${branch}'")
    }
    return "'${branch}'"
}

// Credential with which jenkins/scripts/fetch_build_artifact.sh reads from artifactory.nvidia.com:
// the one that trtllm_utils.writeArtifactoryNetrc puts in the helper's netrc.
LLM_ARTIFACTS_CREDENTIALS_ID = trtllm_utils.llmArtifactsLocation("aws").credential

// The time limit of the image-tag lookup, in minutes. The lookup takes seconds, but neither its
// query of Jenkins nor the read helper has an overall limit, and it runs in "Prepare Environment",
// a stage without one. The limit leaves room for the read helper to give up by itself on a
// location that stalls on every attempt, so that such a lookup fails with the helper's message.
IMAGE_KEY_TO_TAG_LOOKUP_MINUTES = 30

// Returns the image-tag map that /tmp/get_image_key_to_tag.py prints for imageScriptArgs. The
// script reads the map with /tmp/fetch_build_artifact.sh, which reads it from
// artifactory.nvidia.com and authenticates there with a netrc. The
// netrc is removed when the lookup ends. It is in the cpu container's /tmp, which the pod's other
// containers do not mount, so call this inside container("cpu"), and only while nothing from
// params.ref runs in that container: see lookUpImageKeyToTag. A lookup that is still running after
// IMAGE_KEY_TO_TAG_LOOKUP_MINUTES is ended, and fails like any other failed lookup.
def readImageKeyToTag(String imageScriptArgs) {
    def netrcPath = "/tmp/artifactory-netrc-${UUID.randomUUID().toString()}"
    try {
        trtllm_utils.writeArtifactoryNetrc(netrcPath)
        def output = withEnv([
            "ARTIFACTORY_NETRC=${netrcPath}",
            "ARTIFACTORY_CREDENTIAL_ID=${LLM_ARTIFACTS_CREDENTIALS_ID}",
        ]) {
            // timeout ends the lookup at its limit with exit status 124, which fails the step.
            sh(
                script: """
                    timeout --kill-after=30 ${IMAGE_KEY_TO_TAG_LOOKUP_MINUTES}m \\
                        python3 /tmp/get_image_key_to_tag.py ${imageScriptArgs} || {
                        status=\$?
                        if [ "\$status" -eq 124 ]; then
                            echo "The image-tag lookup did not end within ${IMAGE_KEY_TO_TAG_LOOKUP_MINUTES} minutes." >&2
                        fi
                        exit "\$status"
                    }
                """,
                returnStdout: true
            ).trim()
        }
        return output
    } finally {
        sh(label: "Remove Artifactory netrc", script: "rm -f '${netrcPath}'")
    }
}

// The outcome of the image-tag lookup that "Prepare Environment" makes for the container scanning
// stages: [output: the map as JSON text], or [failure: why it could not be read].
imageKeyToTagLookup = null

// Reads the image-tag map when a container scanning stage will need it. It runs before the
// parallel stages start, because one of them runs code from params.ref in the cpu container,
// where the lookup's netrc would be readable. A failed lookup is kept for the container scanning
// stages to report, so that the other stages still run. Call this inside container("cpu").
def lookUpImageKeyToTag() {
    if (!params.runContainerOssScanning && !params.runContainerMalwareScanning) {
        return
    }
    try {
        imageKeyToTagLookup = [output: readImageKeyToTag(getImageScriptArgs())]
    } catch (InterruptedException e) {
        throw e
    } catch (Exception e) {
        imageKeyToTagLookup = [failure: e.toString()]
        echo "The image-tag lookup failed, and the container scanning stages will report it: ${e}"
    }
}

// Returns the image-tag map that lookUpImageKeyToTag read, or fails with that lookup's failure.
def imageKeyToTagOutput() {
    if (imageKeyToTagLookup?.output == null) {
        error("The image-tag map could not be read in Prepare Environment: ${imageKeyToTagLookup?.failure}")
    }
    return imageKeyToTagLookup.output
}

def pulseLicenseScanContainer(llmRepo, ref) {
    // imageTags: key -> [image: <full image:tag>, platform: <platform or empty>]
    def imageTags = [:]
    def token
    container("cpu") {
        def output = imageKeyToTagOutput()
        println("Container image key-to-tag mapping for branch '${params.ref}':\n${output}")
        def containerTagMap = new JsonSlurperClassic().parseText(output)
        imageTags["release_amd64"] = [image: containerTagMap["NGC Release Image amd64"], platform: "linux/amd64"]
        imageTags["release_arm64"] = [image: containerTagMap["NGC Release Image arm64"], platform: "linux/arm64"]

        def baseImage = sh(script: "grep -m1 '^ARG BASE_IMAGE=' docker/Dockerfile.multi | cut -d= -f2", returnStdout: true).trim()
        def baseTag = sh(script: "grep -m1 '^ARG BASE_TAG=' docker/Dockerfile.multi | cut -d= -f2", returnStdout: true).trim()
        imageTags["base_amd64"] = [image: "${baseImage}:${baseTag}", platform: "linux/amd64"]
        imageTags["base_arm64"] = [image: "${baseImage}:${baseTag}", platform: "linux/arm64"]

        sh "command -v jq >/dev/null || (apt-get update -y && apt-get install -y jq)"
        withCredentials([
            usernamePassword(
                credentialsId: 'trtllm-artifactory-credentials',
                usernameVariable: 'ARTIFACTORY_USER',
                passwordVariable: 'ARTIFACTORY_PASSWORD'
            ),
            usernamePassword(
                credentialsId: 'svc_tensorrt_gitlab_read_api_token',
                usernameVariable: 'GITLAB_REGISTRY_USER',
                passwordVariable: 'GITLAB_REGISTRY_PASSWORD'
            ),
            string(credentialsId: 'default-git-url', variable: 'DEFAULT_GIT_URL')
        ]) {
            sh '''
                set +x
                jq -n \
                    --arg artifactoryAuth "$(printf '%s' "${ARTIFACTORY_USER}:${ARTIFACTORY_PASSWORD}" | base64 | tr -d '\n')" \
                    --arg gitlabRegistry "${DEFAULT_GIT_URL}:5005" \
                    --arg gitlabRegistryAuth "$(printf '%s' "${GITLAB_REGISTRY_USER}:${GITLAB_REGISTRY_PASSWORD}" | base64 | tr -d '\n')" \
                    '{auths: {
                        "artifactory.nvidia.com": {auth: $artifactoryAuth},
                        ($gitlabRegistry): {auth: $gitlabRegistryAuth}
                    }}' > docker_config_license.json
                set -x
            '''
        }
        token = getPulseToken("x9thwm-cootr2q1jdv5p7b8iw4fs4ob3x6nqqsoznyk", "nspect.verify%20scan.anchore")
        if (!token) {
            throw new Exception("Invalid token get")
        }
    }
    container("pulse-container-scanner") {
        sh "mkdir -p /root/.docker && cp docker_config_license.json /root/.docker/config.json"
        withEnv([
            "NSPECT_ID=NSPECT-95LK-6FZF",
            "SSA_TOKEN=${token}",
        ]) {
            imageTags.each { key, entry ->
                def platform = entry.platform.replace("linux/", "")
                def outputDir = "scan_report/${key}"
                sh "mkdir -p ${outputDir}"
                echo "Scanning ${key}: ${entry.image} (${entry.platform}) -> ${outputDir}"
                trtllm_utils.llmRetry(3, "pulse-cli scan ${entry.image}", {
                    sh(
                        script: """
                            scan_tmp=\$(mktemp -d /tmp/pulse-scan-XXXXXX)
                            trap 'rm -rf "\$scan_tmp" /tmp/stereoscope* /tmp/anchore* /tmp/syft*' EXIT
                            TMPDIR="\$scan_tmp" pulse-cli -n \$NSPECT_ID scan-image -i ${entry.image} --platform ${entry.platform} --sbom=cyclonedx-json --output-dir=${outputDir} -o
                        """,
                        label: "Scan ${entry.image}"
                    )
                })
            }
        }
    }
}
def pulseMalwareScanContainer(llmRepo, ref) {
    // imageTags: key -> [image: <full image:tag>, platform: <platform or empty>]
    def imageTags = [:]
    def token
    container("cpu") {
        def output = imageKeyToTagOutput()
        println("Container image key-to-tag mapping for branch '${params.ref}':\n${output}")
        def containerTagMap = new JsonSlurperClassic().parseText(output)
        imageTags["release_amd64"] = [image: containerTagMap["NGC Release Image amd64"], platform: "linux/amd64"]
        imageTags["release_arm64"] = [image: containerTagMap["NGC Release Image arm64"], platform: "linux/arm64"]
        imageTags["devel_amd64"] = [image: containerTagMap["NGC Devel Image amd64"], platform: "linux/amd64"]
        imageTags["devel_arm64"] = [image: containerTagMap["NGC Devel Image arm64"], platform: "linux/arm64"]

        sh "command -v jq >/dev/null || (apt-get update -y && apt-get install -y jq)"
        withCredentials([
            usernamePassword(
                credentialsId: 'trtllm-artifactory-credentials',
                usernameVariable: 'ARTIFACTORY_USER',
                passwordVariable: 'ARTIFACTORY_PASSWORD'
            ),
            usernamePassword(
                credentialsId: 'svc_tensorrt_gitlab_read_api_token',
                usernameVariable: 'GITLAB_REGISTRY_USER',
                passwordVariable: 'GITLAB_REGISTRY_PASSWORD'
            ),
            string(credentialsId: 'default-git-url', variable: 'DEFAULT_GIT_URL')
        ]) {
            sh '''
                set +x
                jq -n \
                    --arg artifactoryAuth "$(printf '%s' "${ARTIFACTORY_USER}:${ARTIFACTORY_PASSWORD}" | base64 | tr -d '\n')" \
                    --arg gitlabRegistry "${DEFAULT_GIT_URL}:5005" \
                    --arg gitlabRegistryAuth "$(printf '%s' "${GITLAB_REGISTRY_USER}:${GITLAB_REGISTRY_PASSWORD}" | base64 | tr -d '\n')" \
                    '{auths: {
                        "artifactory.nvidia.com": {auth: $artifactoryAuth},
                        ($gitlabRegistry): {auth: $gitlabRegistryAuth}
                    }}' > docker_config_malware.json
                set -x
            '''
        }
        token = getPulseToken("x9thwm-cootr2q1jdv5p7b8iw4fs4ob3x6nqqsoznyk", "nspect.verify%20pms.read.malware%20pms.scan.image%20pcsf.verify.skopeo")
        if (!token) {
            throw new Exception("Invalid token get")
        }
    }
    container("pulse-malware-scanner") {
        sh "mkdir -p /root/.docker && cp docker_config_malware.json /root/.docker/config.json"
        withEnv([
            "NSPECT_ID=NSPECT-95LK-6FZF",
            "SSA_TOKEN=${token}",
        ]) {
            def failedScans = []
            imageTags.each { key, entry ->
                def platform = entry.platform.replace("linux/", "")
                def outputDir = "scan_report/${key}"
                sh "mkdir -p ${outputDir}"
                echo "Scanning ${key}: ${entry.image} (${entry.platform}) -> ${outputDir}"
                try {
                    sh(
                        script: "pulse-malware-scanner-cli -n \$NSPECT_ID image-scan --image-ref ${entry.image} --output-dir=${outputDir} --wait-sec=300 --wait-retries=3 --tenant=general-access",
                        label: "Scan ${entry.image}"
                    )
                    sh "ls ${outputDir}"
                    def reportFiles = findFiles(glob: "${outputDir}/malware_report_*.json")
                    if (reportFiles.length == 0) {
                        throw new Exception("No malware_report_*.json files found in ${outputDir} for ${entry.image}")
                    }
                    reportFiles.each { reportFile ->
                        def report = new JsonSlurperClassic().parseText(readFile(reportFile.path))
                        def success = report.success
                        def status = report.data?.status
                        echo "Malware scan result for ${entry.image} (${reportFile.name}): success=${success}, status=${status}"
                        if (!(success == true && status == "CLEAN")) {
                            throw new Exception("Malware scan failed for ${entry.image} (${reportFile.name}): success=${success}, status=${status}")
                        }
                    }
                } catch (Exception e) {
                    if (e instanceof org.jenkinsci.plugins.workflow.steps.FlowInterruptedException) {
                        throw e
                    }
                    echo "Malware scan failed for ${entry.image}, continuing with next image: ${e.getMessage()}"
                    failedScans << "${entry.image}: ${e.getMessage()}"
                }
            }
            if (failedScans) {
                unstable("Malware scan failed for ${failedScans.size()} image(s):\n${failedScans.join('\n')}")
            }
        }
    }
}

def processScanResults(ref) {
    container("cpu") {
        def ELASTICSEARCH_POST_URL = "http://nvdataflow.nvidia.com/dataflow/swdl-tensorrt-infra-plc-scan/posting"
        def ELASTICSEARCH_PREAPPROVED_POST_URL = "http://nvdataflow.nvidia.com/dataflow/swdl-tensorrt-infra-plc-pre-approve/posting"
        def ELASTICSEARCH_QUERY_URL = "https://gpuwa.nvidia.com/elasticsearch"
        def TRTLLM_ES_INDEX_BASE = "df-swdl-tensorrt-infra-plc-scan"
        def jobPath = env.JOB_NAME.replaceAll("/", "%2F")
        def pipelineUrl = "${env.JENKINS_URL}blue/organizations/jenkins/${jobPath}/detail/${jobPath}/${env.BUILD_NUMBER}/pipeline"
        def postMergeArgs = ""
        if (params.postMergePipelineName?.trim()) {
            postMergeArgs += " --post-merge-pipeline-name ${params.postMergePipelineName}"
        }
        if (params.postMergeBuildNumber?.trim()) {
            postMergeArgs += " --post-merge-build-number ${params.postMergeBuildNumber}"
        }
        withCredentials([string(credentialsId: 'CORA_SLACK_BOT_TOKEN', variable: 'CORA_BOT_TOKEN')]) {
            withEnv([
                "TRTLLM_ES_POST_URL=${ELASTICSEARCH_POST_URL}",
                "TRTLLM_ES_PREAPPROVED_POST_URL=${ELASTICSEARCH_PREAPPROVED_POST_URL}",
                "TRTLLM_ES_QUERY_URL=${ELASTICSEARCH_QUERY_URL}",
                "TRTLLM_ES_INDEX_BASE=${TRTLLM_ES_INDEX_BASE}",
                "CORA_SLACK_BOT_TOKEN=${CORA_BOT_TOKEN}"
            ]) {
                sh """
                    python3 -m venv venv
                    venv/bin/pip install 'requests>=2.32.4,<3' elasticsearch==7.13.4
                """
                def skipArgs = ""
                def sbomExists = fileExists("${pwd()}/scan_report/source_code/sbom.json")
                if (!params.runSourceCodeScanning || !sbomExists) {
                    if (!sbomExists && params.runSourceCodeScanning) {
                        echo "WARNING: Source code SBOM not found at scan_report/source_code/sbom.json; skipping SBOM analysis."
                    }
                    skipArgs += " --skip-source-code"
                }
                if (!params.runContainerOssScanning) {
                    skipArgs += " --skip-container"
                }
                def token = getPulseToken("4ubglassowmtsi7ogqwarmut7msn1q5ynts62fwnr1i", "public.api:read")
                def output = withEnv(["LICENSE_CHECK_TOKEN=${token}"]) {
                    sh(script: """
                        venv/bin/python /tmp/pulse_in_pipeline_scanning/main.py \
                            --build-url ${pipelineUrl} \
                            --build-number ${env.BUILD_NUMBER} \
                            --ref ${ref} \
                            --report-directory ${pwd()}/scan_report \
                            --scan-mode ${params.scanMode}${skipArgs}
                    """, returnStdout: true).trim()
                }
                def result = new JsonSlurperClassic().parseText(output)
                if (result.status == "unstable") {
                    echo "New risks detected: ${result.detail}"
                    if (result.needs_manual_review) {
                        needsManualReview = true
                        manualReviewUrl = pipelineUrl
                        def candidates = result.preapproved_candidates ?: []
                        writeJSON file: "${pwd()}/preapproved_candidates.json",
                                  json: candidates
                        sh """
                            rm -rf plc_preapprove_bundle
                            mkdir -p plc_preapprove_bundle
                            cp -r /tmp/pulse_in_pipeline_scanning plc_preapprove_bundle/pulse_in_pipeline_scanning
                            mv preapproved_candidates.json plc_preapprove_bundle/preapproved_candidates.json
                            chmod -R a+rX plc_preapprove_bundle
                        """
                        stash name: "plc-preapprove-bundle", includes: "plc_preapprove_bundle/**"
                    }
                    if (result.detected_licenses) {
                        def colWidths = [scan_type: 9, dependency_name: 15, license: 7, corrected_license: 17, is_nvidia_proprietary: 17]
                        result.detected_licenses.each { entry ->
                            colWidths.scan_type             = Math.max(colWidths.scan_type,             entry.scan_type.toString().length())
                            colWidths.dependency_name       = Math.max(colWidths.dependency_name,       entry.dependency_name.toString().length())
                            colWidths.license               = Math.max(colWidths.license,               entry.license.toString().length())
                            colWidths.corrected_license     = Math.max(colWidths.corrected_license,     entry.corrected_license.toString().length())
                            colWidths.is_nvidia_proprietary = Math.max(colWidths.is_nvidia_proprietary, entry.is_nvidia_proprietary.toString().length())
                        }
                        def sep  = "+-${'-' * colWidths.scan_type}-+-${'-' * colWidths.dependency_name}-+-${'-' * colWidths.license}-+-${'-' * colWidths.corrected_license}-+-${'-' * 13}-+-${'-' * colWidths.is_nvidia_proprietary}-+"
                        def rows = [sep,
                                    "| ${'SCAN TYPE'.padRight(colWidths.scan_type)} | ${'DEPENDENCY NAME'.padRight(colWidths.dependency_name)} | ${'LICENSE'.padRight(colWidths.license)} | ${'CORRECTED LICENSE'.padRight(colWidths.corrected_license)} | IS PERMISSIVE | ${'IS NV PROPRIETARY'.padRight(colWidths.is_nvidia_proprietary)} |",
                                    sep]
                        result.detected_licenses.each { entry ->
                            rows << "| ${entry.scan_type.toString().padRight(colWidths.scan_type)} | ${entry.dependency_name.toString().padRight(colWidths.dependency_name)} | ${entry.license.toString().padRight(colWidths.license)} | ${entry.corrected_license.toString().padRight(colWidths.corrected_license)} | ${entry.is_permissive.toString().padRight(13)} | ${entry.is_nvidia_proprietary.toString().padRight(colWidths.is_nvidia_proprietary)} |"
                        }
                        rows << sep
                        detectedLicensesTable = "Non-permissive licenses detected:\n${rows.join('\n')}"
                        if (params.scanMode in ["monitor", "pre_merge"]) {
                            echo detectedLicensesTable
                            currentBuild.description = "⚠️ Non-permissive licenses detected — click 'Console Output' to review"
                        }
                    }
                    if (result.detected_vulnerabilities && params.scanMode in ["monitor", "pre_merge"]) {
                        def vulnCols = [
                            [title: 'SCAN TYPE',       key: 'scan_type'],
                            [title: 'PACKAGE NAME',    key: 'package_name'],
                            [title: 'PACKAGE VERSION', key: 'package_version'],
                            [title: 'SEVERITY',        key: 'severity'],
                            [title: 'CVE',             key: 'cve'],
                            [title: 'FIX VERSION',     key: 'fix_version'],
                        ]
                        // Plain index loops: Collection.max() is blocked by the script sandbox, and the
                        // implicit `it` of `indices.collect {}` is null under the CPS transform.
                        def vulnWidths = []
                        for (int c = 0; c < vulnCols.size(); c++) {
                            int width = vulnCols[c].title.length()
                            for (def entry : result.detected_vulnerabilities) {
                                width = Math.max(width, entry[vulnCols[c].key].toString().length())
                            }
                            vulnWidths << width
                        }
                        def vulnSep = "+"
                        def vulnHeader = "|"
                        for (int c = 0; c < vulnCols.size(); c++) {
                            vulnSep += '-' * (vulnWidths[c] + 2) + "+"
                            vulnHeader += " " + vulnCols[c].title.padRight(vulnWidths[c]) + " |"
                        }
                        def vulnRows = [vulnSep, vulnHeader, vulnSep]
                        for (def entry : result.detected_vulnerabilities) {
                            def row = "|"
                            for (int c = 0; c < vulnCols.size(); c++) {
                                row += " " + entry[vulnCols[c].key].toString().padRight(vulnWidths[c]) + " |"
                            }
                            vulnRows << row
                        }
                        vulnRows << vulnSep
                        echo "New vulnerabilities detected:\n${vulnRows.join('\n')}"
                    }
                    if (result.dashboard_url) {
                        echo "Dashboard: ${result.dashboard_url}"
                    }
                    scanResultUnstable = true
                } else {
                    echo "No new risks detected."
                }
            }
        }
    }
}

llmRepoUrl = ""
needsManualReview = false
manualReviewUrl = ""
detectedLicensesTable = ""
scanResultUnstable = false
manuallyApproved = false

pipeline {
    agent none
    parameters {
        string(name: 'ref', defaultValue: 'main', description: 'Branch name or commit SHA (7–40 hex chars) to check out; branch push steps are skipped when a commit SHA is provided')
        choice(name: 'repoUrlKey', choices: ['tensorrt_llm_github','tensorrt_llm_internal', 'tensorrt_llm_github_sync', 'github_fork'], description: "The repo url to process")
        string(name: 'forkOwner', defaultValue: '', description: 'Name of the fork owner, need to select \"github_fork\" for repoUrlKey, otherwise it will be ignored')
        string(name: 'postMergePipelineName', defaultValue: '', description: 'Optional: post-merge pipeline job name to associate with this scan')
        string(name: 'postMergeBuildNumber', defaultValue: '', description: 'Optional: post-merge pipeline build number to associate with this scan')
        choice(name: 'scanMode', choices: ['monitor','release','pre_merge'], description: "When set to monitor, only report newly introduced dependencies. When set to release, will report all detected risks")
        booleanParam(name: 'runSourceCodeScanning', defaultValue: true, description: 'Run Source Code OSS Scanning (lock file generation + Pulse OSS scan)')
        booleanParam(name: 'runContainerOssScanning', defaultValue: true, description: 'Run Container OSS Scanning (Pulse container scan)')
        booleanParam(name: 'runContainerMalwareScanning', defaultValue: false, description: 'Run Container Malware Scanning (Pulse container scan)')
        booleanParam(name: 'runSonarQube', defaultValue: true, description: 'Run SonarQube Code Analysis')
        string(name: 'slack_thread_id', defaultValue: '', description: 'Optional: Slack thread to reply in via the Cora bot; when empty the message goes to the swdl-trtllm-plc channel')
    }
    options {
        skipDefaultCheckout()
        timestamps()
        disableRestartFromStage()
    }
    environment {
        REF = "${params.ref}"
    }

    triggers {
        // Schedule is only active when running from the official pipeline folder.
        // Jobs in other folders (e.g. personal/dev pipelines) will have no cron trigger.
        parameterizedCron(env.JOB_NAME.startsWith('LLM/helpers/') ? '''
            H 2 * * * %ref=main;repoUrlKey=tensorrt_llm_github;scanMode=monitor
        ''' : '')
    }
    stages {
        stage("PLC Scan & Result Processing") {
            agent {
                kubernetes createScanPodConfig()
            }
            stages {
                stage("Prepare Environment") {
                    steps {
                        script {
                            container("cpu") {
                                // Bound setup separately so lookUpImageKeyToTag() hits its own 30m shell
                                // timeout (letting non-container scans run) instead of a stage interrupt.
                                timeout(time: 30, unit: 'MINUTES') {
                                    llmRepoUrl = getLLMRepo()
                                    installTools()
                                    savePipelineScripts()
                                    checkoutSource()
                                    validateRef()
                                }
                                lookUpImageKeyToTag()
                            }
                        }
                    }
                }
                stage('Run TRT-LLM PLC Jobs') {
                    options { timeout(time: 120, unit: 'MINUTES') }
                    parallel {
                        stage("Source Code OSS Scanning") {
                            when {
                                expression { return params.runSourceCodeScanning }
                            }
                            steps {
                                script {
                                    generateLockFiles(llmRepoUrl, env.REF)
                                    pulseScanSourceCode(llmRepoUrl, env.REF)
                                }
                            }
                        }
                        stage("Container OSS Scanning") {
                            when {
                                expression { return params.runContainerOssScanning }
                            }
                            steps {
                                script {
                                    pulseLicenseScanContainer(llmRepoUrl, env.REF)
                                }
                            }
                        }
                        stage("Container Malware Scanning") {
                            when {
                                expression { return params.runContainerMalwareScanning }
                            }
                            steps {
                                script {
                                    pulseMalwareScanContainer(llmRepoUrl, env.REF)
                                }
                            }
                        }
                        stage("SonarQube Code Analysis") {
                            when {
                                expression { return params.runSonarQube }
                            }
                            steps {
                                script {
                                    sonarScan()
                                }
                            }
                        }
                    }
                }
                stage("Process In Pipeline Scan Result") {
                    options { timeout(time: 60, unit: 'MINUTES') }
                    steps {
                        script {
                            processScanResults(env.REF)
                        }
                    }
                }
            }
        }
        stage("Manual License Review") {
            when {
                expression { return needsManualReview }
            }
            steps {
                script {
                    if (detectedLicensesTable) {
                        echo detectedLicensesTable
                    }
                    currentBuild.description = "⚠️ Manual approval required — click 'Console Output' to review licenses, then approve or abort"
                    def slackReport = "New licenses detected in release mode (${params.ref} branch). Manual approval required before release."
                    slackSend(
                        channel: params.slack_thread_id?.trim() ?: 'swdl-trtllm-plc',
                        tokenCredentialId: 'CORA_SLACK_BOT_TOKEN',
                        botUser: true,
                        message: "${slackReport}\n<${manualReviewUrl}|Review licenses>",
                    )
                    timeout(time: 96, unit: 'HOURS') {
                        input(
                            message: "New licenses detected in release mode. Please review the licenses listed above and confirm they are all approved for release.",
                            ok: "Approve"
                        )
                    }
                    manuallyApproved = true
                }
            }
        }
        stage("Submit Preapproved Licenses") {
            when {
                beforeAgent true
                expression { return manuallyApproved }
            }
            agent {
                kubernetes createPreapprovePodConfig()
            }
            options { timeout(time: 15, unit: 'MINUTES') }
            steps {
                script {
                    container("cpu") {
                        unstash "plc-preapprove-bundle"
                        def ELASTICSEARCH_PREAPPROVED_POST_URL = "http://nvdataflow.nvidia.com/dataflow/swdl-tensorrt-infra-plc-pre-approve/posting"
                        def ELASTICSEARCH_QUERY_URL = "https://gpuwa.nvidia.com/elasticsearch"
                        def TRTLLM_ES_INDEX_BASE = "df-swdl-tensorrt-infra-plc-scan"
                        withEnv([
                            "TRTLLM_ES_PREAPPROVED_POST_URL=${ELASTICSEARCH_PREAPPROVED_POST_URL}",
                            "TRTLLM_ES_QUERY_URL=${ELASTICSEARCH_QUERY_URL}",
                            "TRTLLM_ES_INDEX_BASE=${TRTLLM_ES_INDEX_BASE}",
                        ]) {
                            sh """
                                python3 -m venv preapprove-venv
                                preapprove-venv/bin/pip install 'requests>=2.32.4,<3' elasticsearch==7.13.4
                                preapprove-venv/bin/python plc_preapprove_bundle/pulse_in_pipeline_scanning/submit_preapproved_candidates.py plc_preapprove_bundle/preapproved_candidates.json
                            """
                        }
                    }
                }
            }
        }
    } // stages
    post {
        always {
            script {
                if (scanResultUnstable && !manuallyApproved) {
                    currentBuild.result = 'UNSTABLE'
                }
            }
        }
    }
} // pipeline
