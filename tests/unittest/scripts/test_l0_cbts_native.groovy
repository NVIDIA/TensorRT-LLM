/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import org.codehaus.groovy.control.CompilationUnit
import org.codehaus.groovy.control.Phases

static List<String> extractMethods(File groovyFile, List<String> requiredNames) {
    def unit = new CompilationUnit()
    unit.addSource(groovyFile)
    unit.compile(Phases.CONVERSION)
    def lines = groovyFile.readLines('UTF-8')
    def byName = unit.AST.modules[0].methods.collectEntries { m ->
        [(m.name): lines.subList(m.lineNumber - 1, m.lastLineNumber).join('\n')]
    }
    requiredNames.each { nm ->
        assert byName.containsKey(nm) : "Missing method ${nm} in ${groovyFile}"
    }
    return requiredNames.collect { byName[it] }
}

File l0TestFile = new File(args[0])
File jenkinsDir = l0TestFile.parentFile
File mrFile = new File(jenkinsDir, 'L0_MergeRequest.groovy')
File buildFile = new File(jenkinsDir, 'Build.groovy')

// 1) Evaluate real `isCbtsNativeCoverageEnabled()` AST from `jenkins/L0_MergeRequest.groovy`
def mrMethods = extractMethods(mrFile, ['isCbtsNativeCoverageEnabled'])
def evalNativeSwitch = { Object paramVal, Object envVal, boolean fieldVal ->
    def pMap = [:]
    if (paramVal != null) {
        pMap['enableCbtsNativeCoverage'] = paramVal
    }
    def eMap = [:]
    if (envVal != null) {
        eMap['ENABLE_CBTS_NATIVE_COVERAGE'] = envVal
    }
    def b = new Binding([
        params: pMap,
        env: eMap,
        ENABLE_CBTS_NATIVE_COVERAGE: fieldVal,
    ])
    return new GroovyShell(b).parse(mrMethods.join('\n')).isCbtsNativeCoverageEnabled()
}

assert evalNativeSwitch(null, null, true) == true
assert evalNativeSwitch(null, null, false) == false
assert evalNativeSwitch('', '', true) == true
assert evalNativeSwitch('', '', false) == false
assert evalNativeSwitch(Boolean.FALSE, null, true) == false
assert evalNativeSwitch('false', null, true) == false
assert evalNativeSwitch('true', '0', false) == true
assert evalNativeSwitch(null, '0', true) == false
assert evalNativeSwitch(null, '1', false) == true

// 2) Evaluate real `copyCachedArtifacts`, `verifyCachedBuildCommitMatches`, and
//    `uploadCbtsSidecarArtifacts` AST from `jenkins/Build.groovy`
def buildMethods = extractMethods(buildFile, [
    'cbtsGraphArchForTar',
    'parseCommitFromBuildInfoText',
    'verifyCachedBuildCommitMatches',
    'cbtsSidecarArtifactsForBuild',
    'copyCachedArtifacts',
    'uploadCbtsSidecarArtifacts',
])

def shaOk = 'a' * 40
def shaStale = 'b' * 40

def runBuildScenario = { Map cfg ->
    def state = [
        postUrls: [],
        uploadedSidecars: [],
        logs: [],
    ]
    def stubHeader = '''
        def stage(String n, Closure c) { return c.call() }
        def catchError(Map m = [:], Closure c) {
            try {
                return c.call()
            } catch (InterruptedException ie) {
                throw ie
            } catch (Exception ex) {
                state.logs.add("catchError:" + ex.message)
                return null
            }
        }
        def withEnv(List e, Closure c) { return c.call() }
        def pwd(Map m = [:]) {
            state.pwdCalls = (state.pwdCalls ?: 0) + 1
            if (state.pwdException != null && (state.pwdThrowCall == 0 || state.pwdCalls == state.pwdThrowCall)) {
                throw state.pwdException
            }
            return '/tmp/ws'
        }
        def echo(Object msg) { state.logs.add(msg.toString()) }
        def error(String msg) { throw new RuntimeException(msg) }
        def sh(Map m) {
            if (m.returnStatus) {
                return state.rmExitCode
            }
            if (m.returnStdout) {
                return state.buildInfoStatus
            }
            return null
        }
        def fileExists(String p) {
            if (state.fileExistsException != null) { throw state.fileExistsException }
            return state.buildInfoExists
        }
        def readFile(Map m) { return state.buildInfoBody }
        def cachedArtifactExists(String p, String n) { return state.wheelExists }
        def cachedWheelHasRequiredBolt(String p, String n) { return true }
        def artifactoryFailureMessage(String inst, String p, String st, String op) {
            return "artifactory ${op} failed: ${st}"
        }
        def artifactoryRequestStatus(String method, String url, String netrc) {
            assert method == 'POST'
            state.postUrls.add(url)
            if (url.contains('cbts-coverage/')) {
                if (state.sidecarException != null) {
                    throw state.sidecarException
                }
                return state.sidecarCopyStatus
            }
            return state.wheelCopyStatus
        }
        def uploadArtifacts(Map arts, String prefix, int retries, String srv) {
            if (state.uploadException != null) {
                throw state.uploadException
            }
            state.uploadedSidecars.add([arts: arts, prefix: prefix])
        }
    '''
    state.rmExitCode = cfg.get('rmExitCode', 0)
    state.buildInfoStatus = cfg.get('buildInfoStatus', '200')
    state.buildInfoExists = cfg.get('buildInfoExists', true)
    state.buildInfoBody = cfg.get('buildInfoBody', "commit=${shaOk}\nbranch=main\n")
    state.wheelExists = cfg.get('wheelExists', true)
    state.wheelCopyStatus = cfg.get('wheelCopyStatus', '200')
    state.sidecarCopyStatus = cfg.get('sidecarCopyStatus', '200')
    state.sidecarException = cfg.get('sidecarException', null)
    state.uploadException = cfg.get('uploadException', null)
    state.pwdException = cfg.get('pwdException', null)
    state.pwdThrowCall = cfg.get('pwdThrowCall', 0)
    state.pwdCalls = 0
    state.fileExistsException = cfg.get('fileExistsException', null)

    def trtllmUtils = [
        llmArtifactsUrl: { String inst, String p -> "https://artifactory.example/${p}" },
        llmArtifactsLocalRepoPath: { String inst, String p -> p },
        llmArtifactsRepoPath: { String inst, String p -> p },
        writeArtifactoryNetrc: { String p -> },
    ]
    def b = new Binding([
        state: state,
        CBTS_NATIVE_COLLECTION_FLAG: cfg.get('collectionEnabled', true),
        LLM_ARTIFACTS_LOCATIONS: [aws: [root: 'https://artifactory.example']],
        UPLOAD_PATH: cfg.get('uploadPath', 'repo/new+2'),
        env: [gitlabCommit: cfg.get('expectedCommit', shaOk)],
        trtllm_utils: trtllmUtils,
    ])
    def scriptObj = new GroovyShell(b).parse(stubHeader + '\n' + buildMethods.join('\n'))
    return [script: scriptObj, state: state]
}

def canonArts = ['TensorRT-LLM.tar.gz': 'build/TensorRT-LLM.tar.gz']

// Scenario 1: Same-commit valid sidecar -> wheel POST + sidecar POST (`+` encoded as `%2B`), returns `true`
def s1 = runBuildScenario([:])
assert s1.script.copyCachedArtifacts('Reuse', 'repo/reuse+1', canonArts) == true
def s1SidecarPosts = s1.state.postUrls.findAll { it.contains('cbts-coverage/') }
assert s1SidecarPosts.size() == 1 && s1SidecarPosts[0].contains('reuse%2B1') && s1SidecarPosts[0].contains('new%2B2')

// Scenario 2 & 3: `404` and `500` sidecar copy keep wheel reuse `true`
['404', '500'].each { code ->
    def sc = runBuildScenario([sidecarCopyStatus: code])
    assert sc.script.copyCachedArtifacts('Reuse', 'repo/reuse+1', canonArts) == true
    assert sc.state.postUrls.count { it.contains('cbts-coverage/') } == 1
}

// Self-copy (`sourceRoot == targetRoot`) sends 0 sidecar POSTs and keeps reuse `true`
def sSelf = runBuildScenario([uploadPath: 'repo/same'])
assert sSelf.script.copyCachedArtifacts('Reuse', 'repo/same', canonArts) == true
assert sSelf.state.postUrls.count { it.contains('cbts-coverage/') } == 0

// Commit mismatch, `build_info.txt` 404/500, and `build_info.txt` missing `commit=` send 0 sidecar POSTs
[
    [buildInfoBody: "commit=${shaStale}\n"],
    [buildInfoStatus: '404', buildInfoExists: false],
    [buildInfoStatus: '500', buildInfoExists: false],
    [buildInfoBody: "branch=main\n"],
].each { badCfg ->
    def sb = runBuildScenario(badCfg)
    assert sb.script.copyCachedArtifacts('Reuse', 'repo/reuse+1', canonArts) == true
    assert sb.state.postUrls.count { it.contains('cbts-coverage/') } == 0
}

// `IOException` during sidecar copy keeps reuse `true`; `InterruptedException` propagates!
def sIo = runBuildScenario([sidecarException: new IOException('network reset')])
assert sIo.script.copyCachedArtifacts('Reuse', 'repo/reuse+1', canonArts) == true

def sInt = runBuildScenario([sidecarException: new InterruptedException('aborted')])
boolean caughtInterrupt = false
try {
    sInt.script.copyCachedArtifacts('Reuse', 'repo/reuse+1', canonArts)
} catch (InterruptedException expected) {
    caughtInterrupt = true
}
assert caughtInterrupt

// `uploadCbtsSidecarArtifacts`: swallows `IOException`, rethrows `InterruptedException`
def uIo = runBuildScenario([uploadException: new IOException('artifactory 503')])
uIo.script.uploadCbtsSidecarArtifacts(['cbts-coverage/native_build_graph_x86_64.json.gz': 'g.gz'])
assert uIo.state.logs.any { it.contains('WARNING:') }

def uInt = runBuildScenario([uploadException: new InterruptedException('abort upload')])
boolean caughtUploadInt = false
try {
    uInt.script.uploadCbtsSidecarArtifacts(['cbts-coverage/native_build_graph_x86_64.json.gz': 'g.gz'])
} catch (InterruptedException expected) {
    caughtUploadInt = true
}
assert caughtUploadInt

// `pwd(tmp: true)` IOException inside `verifyCachedBuildCommitMatches` & `fileExists` IOException inside `uploadCbtsSidecarArtifacts` are caught non-fatally!
def sPwdDirect = runBuildScenario([pwdException: new IOException('tmp dir unavailable')])
assert sPwdDirect.script.verifyCachedBuildCommitMatches('repo/reuse+1', shaOk, '/tmp/n') == false
def sPwdIo = runBuildScenario([pwdException: new IOException('tmp dir unavailable'), pwdThrowCall: 2])
assert sPwdIo.script.copyCachedArtifacts('Reuse', 'repo/reuse+1', canonArts) == true
def uFeIo = runBuildScenario([fileExistsException: new IOException('remoting channel glitch')])
uFeIo.script.uploadCbtsSidecarArtifacts(['cbts-coverage/native_build_graph_x86_64.json.gz': 'g.gz'])
assert uFeIo.state.logs.any { it.contains('WARNING:') }

// 3) Evaluate real `getPytestBaseCommandLine` AST from `jenkins/L0_Test.groovy` under CBTS mode
def l0TestMethods = extractMethods(l0TestFile, [
    'escapeShellDoubleQuoted',
    'getPytestBaseCommandLine',
    'isPostMergeStage',
    'isCbtsStage',
])
def evalPytestCmd = { Map gVars ->
    def b = new Binding([
        TESTER_CORES: 4,
        TESTER_CPU_ONLY_CORES: 2,
        FLASHINFER_CCACHE_DEFAULT: '${TRTLLM_FLASHINFER_CCACHE:-1}',
        MODEL_CACHE_DIR: 'models',
        ENABLE_UPLOAD_TEST_RESULTS: false,
        DETAILED_LOG: 'detailed_log',
        CBTS_COVERAGE: 'cbts_coverage',
        CBTS_EXCLUDE_STAGES: [],
        testFilter: [cbts_coverage: true],
        globalVars: gVars,
    ])
    def script = new GroovyShell(b).parse('def isInfraDryRun() { return false }\n' + l0TestMethods.join('\n'))
    return script.getPytestBaseCommandLine('/src', 'DGX_H100-PyTorch-1', '/w.txt', '/out', '/cov.rc').join(' ')
}
assert evalPytestCmd([cbts_native_coverage_collection: true]).contains('CBTS_NATIVE_COLLECTION_FLAG=1')
assert evalPytestCmd([cbts_native_coverage_collection: false]).contains('CBTS_NATIVE_COLLECTION_FLAG=0')
assert evalPytestCmd([:]).contains('CBTS_NATIVE_COLLECTION_FLAG=0')

// Verify the actual `sbatch` export expression from `jenkins/L0_Test.groovy` expands
// `FLASHINFER_CCACHE_DEFAULT` to `1` when unset and `0` when preset in the worker shell.
def l0TestTxt = l0TestFile.getText('UTF-8')
def mExp = (l0TestTxt =~ /(?m)^\s*(export pytestCommand="\\\$\{escapeShellDoubleQuoted\(pytestCommand\)\}")\s*$/)
if (!mExp.find()) {
    mExp = (l0TestTxt =~ /(?m)^\s*(export pytestCommand="\$\{escapeShellDoubleQuoted\(pytestCommand\)\}")\s*$/)
    assert mExp.find() : 'Missing export pytestCommand line in jenkins/L0_Test.groovy'
}
def exportExpr = mExp.group(1)
def rawCmd = evalPytestCmd([cbts_native_coverage_collection: true]).replaceFirst(/\spytest\b.*$/, ' env')
def sbatchBinding = new Binding([pytestCommand: rawCmd])
def sbatchExportLine = new GroovyShell(sbatchBinding).evaluate(
    l0TestMethods.join('\n') + '\nreturn """\n' + exportExpr + '\n"""'
).toString().trim()
for (caseSpec in [[unset: true, exp: '1'], [unset: false, exp: '0']]) {
    def envPrep = caseSpec.unset ? 'unset TRTLLM_FLASHINFER_CCACHE' : 'export TRTLLM_FLASHINFER_CCACHE=0'
    def proc = ['bash', '-c', "set -eu\n${sbatchExportLine}\n${envPrep}\neval \"\$pytestCommand\""].execute()
    def outTxt = proc.inputStream.text
    assert proc.waitFor() == 0
    assert outTxt.readLines().contains("TRTLLM_FLASHINFER_CCACHE=${caseSpec.exp}".toString())
}
