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

// Run the actual frontend selector and its Bash retry loop without Jenkins or SSH.
File pipeline = new File(args[0])
def unit = new CompilationUnit()
unit.addSource(pipeline)
unit.compile(Phases.CONVERSION)
def lines = pipeline.readLines('UTF-8')
def methods = unit.AST.modules[0].methods.findAll {
    it.name in ['shStepExitCode', 'trackSlurmJob']
}.collect { lines.subList(it.lineNumber - 1, it.lastLineNumber).join('\n') }

def loader = new GroovyClassLoader()
def abort = loader.parseClass('package hudson; class AbortException extends IOException { AbortException(String msg) { super(msg) } }')
def binding = new Binding([
    CloudManager: [randomizedSlurmRemotes: { it.reverse() }],
    echo: { String message -> },
])
def dispatch = new GroovyShell(loader, binding).parse('''
class InfraFailure extends Exception {
    static final String PERSISTENT = 'persistent'
    static final String SLURM = 'slurm'
    String detectedPattern
    InfraFailure(message, cause, severity, scope, pattern) {
        super(message.toString(), cause)
        detectedPattern = pattern
    }
}
''' + methods.join('\n').replace('@NonCPS', ''))

def trackLine = lines.findIndexOf { it.trim() == '${trackCmd}' }
assert trackLine > 0
def start = (0..<trackLine).reverse().find { lines[it].trim().startsWith('for attempt in ') }
def end = (trackLine..<lines.size()).find { lines[it].trim() == 'done' }
def loop = lines[start..end].join('\n').replace('\\$', '$').replace('${trackCmd}', 'probe')
def check = { List<List<Integer>> responses, String expected, int expectedStageRetries ->
    def remotes = responses.indices.collect { [host: "node-$it".toString(), ip: "addr-$it".toString()] }
    def visits = []
    def context = [infraRetryMax: 2]
    def observed
    def lastFailure
    try {
        def winner = dispatch.trackSlurmJob(remotes.first(), remotes.reverse(), '42', context) { frontend ->
            int index = visits.size()
            assert frontend.is(remotes[index])
            visits.add(frontend.host)
            def rcList = responses[index]
            String program = '''
                sleep() { :; }
                i=0
                probe() { echo attempt; i=$((i+1)); return "${codes[i-1]:-99}"; }
            ''' + "\ncodes=(" + rcList.join(' ') + ")\n" + loop + '\nexit "$rc"\n'
            def proc = ['bash', '-c', program].execute()
            proc.waitForOrKill(5000)
            assert proc.text.readLines().count('attempt') == rcList.size()
            if (proc.exitValue()) {
                lastFailure = abort.newInstance("script returned exit code ${proc.exitValue()}".toString())
                throw lastFailure
            }
        }
        observed = winner.host
    } catch (Exception e) {
        if (abort.isInstance(e)) {
            assert e.is(lastFailure)
            observed = "exit-${dispatch.shStepExitCode(e)}".toString()
        } else {
            observed = e.detectedPattern
        }
    }
    assert observed == expected
    assert visits == remotes*.host
    assert context.infraRetryMax == expectedStageRetries
}

check([[75], [255, 0]], 'node-1', 2)
check([[75], [255, 255, 255]], 'exit-255', 0)
check([[75], [1, 1, 1]], 'exit-1', 2)
check([[75], [255, 255, 255], [0]], 'node-2', 2)
check([[75], [255, 255, 255], [255, 255, 255]], 'exit-255', 0)
check([[75], [75]], '<typed:slurm-state-unavailable>', 0)
check([[255, 255, 255]], 'exit-255', 2)
