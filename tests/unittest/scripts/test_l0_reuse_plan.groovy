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

import org.codehaus.groovy.ast.CodeVisitorSupport
import org.codehaus.groovy.ast.expr.MethodCallExpression
import org.codehaus.groovy.control.CompilationUnit
import org.codehaus.groovy.control.Phases

def source = new File(args ? args[0] : 'jenkins/L0_Test.groovy')
def lines = source.readLines()
def unit = new CompilationUnit()
unit.addSource(source)
unit.compile(Phases.CONVERSION)
def methods = unit.AST.modules.first().methods.collectEntries { [(it.name): it] }

// Running the helpers alone cannot detect a disconnected pipeline hook.
def hooks = [launchTestJobs: ['applyReusePlan', 'reuseSkipReason'], renderTestDB: ['filterReusePlan'],
             reusePassedTestResults: ['canReuseHistoricalPasses']]
hooks.each { caller, required ->
    def calls = []
    methods[caller].code.visit(new CodeVisitorSupport() {
        void visitMethodCallExpression(MethodCallExpression call) {
            calls << call.methodAsString
            super.visitMethodCallExpression(call)
        }
    })
    assert calls.containsAll(required) : "${caller} must call ${required}"
}

def filters = [reuse_stage_list: ['GPU-1', 'GPU-1-cbts', 'CPU-Build_Docs']]
def configs = [:]
def shell = new GroovyShell(new Binding([
    REUSE_TEST: 'reuse_test', REUSE_PLAN: 'reuse_plan', REUSE_STAGE_LIST: 'reuse_stage_list',
    INFRA_DRY_RUN: 'infra_dry_run', TEST_STAGE_LIST: 'stage_list', EXTRA_STAGE_LIST: 'extra_stage',
    CBTS_RESULT: 'cbts_result', CBTS_STAGE_SUFFIX: '-cbts', UPLOAD_PATH: 'build',
    testStageConfigs: configs, reuseActions: [:], testFilter: filters, echo: { },
    stageInfraScope: ['GPU-1': 'SLURM'], pwd: { options -> 'tmp' },
    fetchOrUsePrefetched: { pipeline, reads, path, dest -> throw new IOException('unavailable') },
]))
def child = shell.parse('''
    class LocalTimeout {
        static run(pipeline, minutes, name, body) { body() }
    }
    class InfraFailure extends Exception {
        static final String TRANSIENT = "TRANSIENT"
        String scope
        InfraFailure(msg, cause, severity, scope, pattern) { super(msg, cause); this.scope = scope }
    }
''' + [
    'isInfraDryRun', 'isExtraStage', 'stageMatchesPattern', 'preserveCbtsShardScope',
    'stageKeyForSplit', 'buildStageConfigs', 'cbtsResizeSplits', 'filterCbtsStageJobs',
    'sortShardNames', 'applyReusePlan', 'isResidualStage', 'canReuseHistoricalPasses',
    'reuseSkipReason', 'filterReusePlan',
].collect { name ->
    def method = methods[name]
    lines[(method.lineNumber - 1)..(method.lastLineNumber - 1)].join('\n').replace('@NonCPS', '')
}.join('\n'))

def configure = { int splits, String mode = 'residual' ->
    configs.clear()
    filters.reuse_plan = [mode: mode, artifact: 'build/reuse_plan/plan.json',
                          families: [GPU: splits], counts: [GPU: [4, 4 - splits, 0]]]
    def stages = child.cbtsResizeSplits(child.buildStageConfigs('GPU', 'gpu', 'db', 4))
    def jobs = child.filterCbtsStageJobs(stages, filters)
    child.applyReusePlan(jobs)
    return jobs
}

def jobs = configure(2, 'shadow')
assert jobs['GPU-1'][2..3] == [1, 4]
assert child.reuseSkipReason('GPU-1') && !child.reuseSkipReason('GPU-4')
child.filterReusePlan(child, 'src', 'GPU-2', 'list', null)

// An unavailable plan must stop every multi-shard split, including an unchanged one.
[0, 1, 2, 4].each { splits ->
    def stages = configure(splits)
    def active = stages.findAll { name, _ -> !child.reuseSkipReason(name) }
    assert active.keySet().toList() == stages.keySet().take(splits).toList()
    active.values().eachWithIndex { config, i -> assert config[2..3] == [i + 1, splits] }
    if (!splits) return
    try {
        child.filterReusePlan(child, 'src', 'GPU-1', 'list', null)
        assert splits == 1
    } catch (Exception failure) {
        assert splits > 1 && failure.class.simpleName == 'InfraFailure' && failure.scope == 'SLURM'
    }
}

filters.reuse_plan = [mode: 'residual']
child.applyReusePlan(jobs)
assert !child.reuseSkipReason('GPU-1') && !child.canReuseHistoricalPasses('GPU-1')
assert child.reuseSkipReason('CPU-Build_Docs')
filters.reuse_plan = null
child.applyReusePlan(jobs)
assert child.reuseSkipReason('GPU-1') && child.canReuseHistoricalPasses('GPU-1')

filters.cbts_result = [cbts_test_db_artifact_path: 'db.tgz', affected_stages: jobs.keySet(),
                       affected_stage_split_counts: jobs.collectEntries { k, v -> [(k): 3] }]
jobs = configure(2)
assert jobs.size() == 3
assert jobs['GPU-2-cbts'][2..3] == [2, 2]
assert !child.reuseSkipReason('GPU-1-cbts') && child.reuseSkipReason('GPU-3-cbts')
assert child.canReuseHistoricalPasses('GPU-1-cbts')
filters.reuse_plan.unwaived = ['GPU']
assert !child.canReuseHistoricalPasses('GPU-1-cbts')
['stage_list', 'extra_stage'].each { option ->
    filters[option] = ['GPU-1']
    def original = configure(0)
    assert original.size() == 4 && original.values().every { it[3] == 4 }
    assert original.keySet().every { !child.reuseSkipReason(it) }
    filters.remove(option)
}
