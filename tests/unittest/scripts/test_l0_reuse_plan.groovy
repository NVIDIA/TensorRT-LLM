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

// Run with groovy from the repository root. Load the pipeline methods without a Jenkins controller.
String methods(String file, List names) {
    def source = new File(file)
    def lines = source.readLines()
    def unit = new CompilationUnit()
    unit.addSource(source)
    unit.compile(Phases.CONVERSION)
    def methods = unit.AST.modules.first().methods
    return names.collect { name ->
        def method = methods.find { it.name == name }
        lines[(method.lineNumber - 1)..(method.lastLineNumber - 1)].join('\n').replace('@NonCPS', '')
    }.join('\n')
}

def settings = [
    REUSE_TEST: 'reuse_test', REUSE_PLAN: 'reuse_plan', REUSE_STAGE_LIST: 'reuse_stage_list',
    INFRA_DRY_RUN: 'infra_dry_run', TEST_STAGE_LIST: 'stage_list', EXTRA_STAGE_LIST: 'extra_stage',
    CBTS_RESULT: 'cbts_result', CBTS_STAGE_SUFFIX: '-cbts', AUTO_TRIGGER_TAG_LIST: 'auto_trigger_tags',
    DYNAMIC_SPLIT_COUNTS: 'dynamic_split_counts',
    env: [JOB_NAME: 'L0_MergeRequest_PR'], runMode: 'full', botRequestedTestReuse: true,
    UPLOAD_PATH: 'build', testStageConfigs: [:], reuseActions: [:], testFilter: [:],
    stageInfraScope: ['GPU-1': 'SLURM'], echo: { println it },
]
def shell = new GroovyShell(new Binding(settings))
def parent = shell.parse(methods('jenkins/L0_MergeRequest.groovy', ['reusePlanMode', 'computeReusePlan']))
assert parent.reusePlanMode([:]) == 'legacy'
settings.env.TRTLLM_TEST_REUSE_MODE = 'shadow'
assert parent.reusePlanMode([:]) == 'shadow'
settings.env.TRTLLM_TEST_REUSE_MODE = 'residual'
assert parent.reusePlanMode([reuse_test: false]) == 'legacy'
assert parent.reusePlanMode([infra_dry_run: true]) == 'legacy'
settings.botRequestedTestReuse = false
assert parent.reusePlanMode([:]) == 'legacy'
settings.botRequestedTestReuse = true
assert parent.reusePlanMode([:]) == 'residual'
def summary = [:]
def uploads = []
settings.putAll([
    LLM_ROOT: 'llm', LLM_ARTIFACTS_CREDENTIALS_ID: 'test',
    pwd: { options -> 'tmp' }, sh: { options -> }, withEnv: { vars, body -> body() },
    writeJSON: { options -> assert options.json.dynamic_split_counts == [GPU: 4] },
    readJSON: { options -> summary }, testResultsDirTarget: { dir -> "build/${dir}/" },
    trtllm_utils: [writeArtifactoryNetrc: { path -> }, uploadArtifacts: { file, target, location ->
        uploads << "${target}${file}".toString()
        if (uploads.size() == 1) throw new IOException('upload failed')
    }],
])
def inputs = [dynamic_split_counts: [GPU: 4], reuse_plan: [mode: parent.reusePlanMode([:])]]
parent.computeReusePlan(inputs)
assert uploads.empty && inputs.reuse_plan == [mode: 'residual']
summary = [families: [GPU: 0], counts: [GPU: [2, 2, 0]]]
parent.computeReusePlan(inputs)
assert uploads.size() == 1 && inputs.reuse_plan == [mode: 'residual']
def failedPlan = inputs.reuse_plan
parent.computeReusePlan(inputs)
assert inputs.reuse_plan.artifact == uploads.last() && inputs.reuse_plan.mode == 'residual'
settings.env.TRTLLM_TEST_REUSE_MODE = 'legacy'

def child = shell.parse('''
    class LocalTimeout {
        static run(pipeline, minutes, name, body) { body() }
    }
    class InfraFailure extends Exception {
        static final String TRANSIENT = "TRANSIENT"
        String scope
        InfraFailure(msg, cause, severity, scope, pattern) { super(msg, cause); this.scope = scope }
    }
    def pwd(Map options) { "tmp" }
    def fetchOrUsePrefetched(pipeline, reads, path, dest) { throw new IOException("unavailable") }
''' + methods('jenkins/L0_Test.groovy', [
    'isInfraDryRun', 'isExtraStage', 'stageMatchesPattern', 'preserveCbtsShardScope',
    'stageKeyForSplit', 'buildStageConfigs', 'cbtsResizeSplits', 'filterCbtsStageJobs',
    'sortShardNames', 'applyReusePlan', 'isResidualStage', 'canReuseHistoricalPasses',
    'reuseSkipReason', 'filterReusePlan',
]))
def filters = settings.testFilter
filters.reuse_stage_list = ['GPU-1', 'GPU-1-cbts', 'CPU-Build_Docs']
def configure = { int splits, String mode ->
    settings.testStageConfigs.clear()
    filters.reuse_plan = [mode: mode, artifact: 'build/reuse_plan/plan.json',
                          families: [GPU: splits], counts: [GPU: [10, 8, 1]]]
    def configs = child.cbtsResizeSplits(child.buildStageConfigs('GPU', 'gpu', 'db', 4))
    def jobs = child.filterCbtsStageJobs(configs, filters)
    child.applyReusePlan(jobs)
    return jobs
}

def jobs = configure(2, 'shadow')
assert jobs['GPU-1'][2..3] == [1, 4]
assert child.reuseSkipReason('GPU-1')
assert child.canReuseHistoricalPasses('GPU-1')
assert !child.reuseSkipReason('GPU-4')
child.filterReusePlan(child, 'src', 'GPU-2', 'list', null)

jobs = configure(2, 'residual')
assert jobs.size() == 4
assert jobs['GPU-2'][2..3] == [2, 2]
assert !child.reuseSkipReason('GPU-1')
assert child.reuseSkipReason('GPU-3').contains('1/10 remaining')
assert child.reuseSkipReason('CPU-Build_Docs')
try {
    child.filterReusePlan(child, 'src', 'GPU-1', 'list', null)
    assert false: 'A missing plan must not mix full and residual lists'
} catch (Exception failure) {
    assert failure.class.simpleName == 'InfraFailure' && failure.scope == 'SLURM'
}
configure(1, 'residual')
child.filterReusePlan(child, 'src', 'GPU-1', 'list', null)
assert configure(0, 'residual').keySet().every { child.reuseSkipReason(it) }
configure(4, 'residual')
assert settings.reuseActions['GPU-1'].filter && !child.reuseSkipReason('GPU-1')
assert child.canReuseHistoricalPasses('GPU-1')
filters.reuse_plan = failedPlan
child.applyReusePlan(jobs)
assert !child.reuseSkipReason('GPU-1') && !child.canReuseHistoricalPasses('GPU-1')
assert child.reuseSkipReason('CPU-Build_Docs')
configure(4, 'residual')
def cadence = child.cbtsResizeSplits(child.buildStageConfigs('GPU-{split}_of_2', 'gpu', 'db', 2))
filters.reuse_stage_list << 'GPU-1_of_2'
child.applyReusePlan(cadence)
assert cadence['GPU-1_of_2'][2..3] == [1, 2]
assert !child.reuseSkipReason('GPU-1_of_2') && settings.reuseActions.isEmpty()

filters.cbts_result = [cbts_test_db_artifact_path: 'db.tgz', affected_stages: jobs.keySet(),
                       affected_stage_split_counts: jobs.collectEntries { k, v -> [(k): 3] }]
jobs = configure(2, 'residual')
assert jobs.keySet().toList() == ['GPU-1-cbts', 'GPU-2-cbts', 'GPU-3-cbts']
assert jobs['GPU-2-cbts'][2..3] == [2, 2]
assert !child.reuseSkipReason('GPU-1-cbts') && child.reuseSkipReason('GPU-3-cbts')
filters.reuse_plan.unwaived = ['GPU']
assert !child.canReuseHistoricalPasses('GPU-1-cbts')
filters.stage_list = ['GPU-1']
jobs = configure(0, 'residual')
assert jobs['GPU-1-cbts'][2..3] == [1, 4]
assert !child.reuseSkipReason('GPU-1-cbts') && settings.reuseActions.isEmpty()
filters.stage_list = null
filters.extra_stage = ['GPU-1']
jobs = configure(0, 'residual')
assert jobs['GPU-1'][2..3] == [1, 4]
assert !child.reuseSkipReason('GPU-1') && settings.reuseActions.isEmpty()
filters.reuse_plan = null
child.applyReusePlan(jobs)
assert child.reuseSkipReason('GPU-1') && settings.reuseActions.isEmpty()
