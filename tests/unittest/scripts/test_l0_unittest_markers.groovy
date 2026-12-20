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

File pipeline = new File(args[0])
def unit = new CompilationUnit()
unit.addSource(pipeline)
unit.compile(Phases.CONVERSION)

def lines = pipeline.readLines('UTF-8')
def methods = unit.AST.modules[0].methods.findAll {
    it.name in ['getPytestBaseCommandLine', 'getMakoArgsFromStageName', 'isPostMergeStage', 'isCbtsStage']
}.collect { lines.subList(it.lineNumber - 1, it.lastLineNumber).join('\n') }
def binding = new Binding([
    TESTER_CORES: 4,
    TESTER_CPU_ONLY_CORES: 2,
    FLASHINFER_CCACHE_DEFAULT: '${TRTLLM_FLASHINFER_CCACHE:-1}',
    MODEL_CACHE_DIR: 'models',
    ENABLE_UPLOAD_TEST_RESULTS: false,
    DETAILED_LOG: 'detailed_log',
    CBTS_COVERAGE: 'cbts_coverage',
    testFilter: [:],
])
// The standalone Groovy shell does not load the Jenkins CPS plugin.
def builder = new GroovyShell(binding).parse(methods.join('\n').replace('@NonCPS', ''))

[
    ['DGX_B200-PyTorch-1',                 'pre_merge',  '(not cpu_only) and not post_merge'],
    ['DGX_B200-PyTorch-1-cbts',            'pre_merge',  '(not cpu_only) and not post_merge'],
    ['CPU-Generic-arm-1',                  'pre_merge',  '(cpu_only) and not post_merge'],
    ['DGX_H100-PyTorch-Sanity-Test-1',     'pre_merge',  'not post_merge'],
    ['GR100-PyTorch-Post-Merge-1',         'post_merge', 'not cpu_only'],
    ['GB300-4_GPUs-PyTorch-Post-Merge-2',  'post_merge', 'not cpu_only'],
].each { stage, phase, expression ->
    assert builder.getMakoArgsFromStageName(stage).contains('stage=' + phase)
    def command = builder.getPytestBaseCommandLine('src', stage, 'waives', 'output', 'coverage')
    assert command.findAll { it.startsWith('--unittest-markexpr=') } == ["--unittest-markexpr='${expression}'"]
    assert command.contains('--test-prefix=' + stage)
}
