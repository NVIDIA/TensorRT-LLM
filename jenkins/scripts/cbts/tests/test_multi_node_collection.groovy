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

// Run from the repository root with GroovyMain; no Jenkins service is needed.
def source = new File('jenkins/L0_Test.groovy').text
def policy = source.substring(source.indexOf('def functionalMultiNodeCoverageTopology('),
                              source.indexOf('def freezeCbtsCoverage('))
def transfer = source.substring(source.indexOf('def pullCbtsCoverageArchive('),
                                source.indexOf('// Print the last `lines`'))
def pipeline = new GroovyShell().parse(policy + transfer + """
CBTS_COVERAGE = 'coverage'
CBTS_EXCLUDE_STAGES = [] as Set
testFilter = [(CBTS_COVERAGE): true]
transfers = []
validations = []
waits = []
Utils = [exec: { options, context ->
    assert options.returnStatus && options.numRetries == 1
    transfers.remove(0)
}]
def scpFromRemoteCmd(remote, source, destination) { return 'scp ' + destination }
def sh(arg) {
    if (arg instanceof Map) { return validations.remove(0) }
    assert arg.startsWith('rm -f ')
}
def sleep(options) { waits.add(options.time) }
def echo(message) { }
""")
pipeline.run()
(1..3).each { shard ->
    assert pipeline.isCbtsStage("GB300-16_GPUs-4_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-${shard}")
    assert pipeline.isCbtsStage("GB300-8_GPUs-2_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-${shard}")
}
assert pipeline.isCbtsStage('DGX_B300-2_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-FUNCTIONAL-ONLY-1')
assert pipeline.isCbtsStage('GB200-8_GPUs-2_Nodes-PyTorch-1')
assert pipeline.isCbtsStage('DGX_B200-4_GPUs-PyTorch-1')
assert pipeline.isCbtsStage('A10-PyTorch-1')
assert !pipeline.isCbtsStage('GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-1')
assert !pipeline.isCbtsStage('GB200-8_GPUs-2_Nodes-PyTorch-3')
pipeline.testFilter.coverage = false
assert !pipeline.isCbtsStage('GB200-8_GPUs-2_Nodes-PyTorch-1')

// A connection reset returns a status, then succeeds on the second transfer.
pipeline.transfers = [255, 0]
pipeline.validations = [0]
assert pipeline.pullCbtsCoverageArchive(null, [:], '/remote/archive', '/local/archive', 'stage')
assert pipeline.waits == [5]
// A successfully transferred but truncated gzip must also be retried.
pipeline.transfers = [0, 0]
pipeline.validations = [1, 0]
pipeline.waits = []
assert pipeline.pullCbtsCoverageArchive(null, [:], '/remote/archive', '/local/archive', 'stage')
assert pipeline.waits == [5]
pipeline.transfers = [255, 255, 255]
pipeline.waits = []
assert !pipeline.pullCbtsCoverageArchive(null, [:], '/remote/archive', '/local/archive', 'stage')
assert pipeline.waits == [5, 10]
pipeline.Utils = [exec: { options, context -> throw new InterruptedException('cancelled') }]
try {
    pipeline.pullCbtsCoverageArchive(null, [:], '/remote/archive', '/local/archive', 'stage')
    assert false: 'must propagate cancellation'
} catch (InterruptedException expected) { }
println 'Multi-node coverage eligibility and archive retries passed'
