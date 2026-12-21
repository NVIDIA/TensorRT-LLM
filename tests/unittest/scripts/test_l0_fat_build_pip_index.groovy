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

import java.util.concurrent.TimeUnit
import org.codehaus.groovy.control.CompilationUnit
import org.codehaus.groovy.control.Phases

File l0File = new File(args.length > 0 ? args[0] : 'jenkins/L0_Test.groovy')
List<String> sourceLines = l0File.readLines('UTF-8')

def unit = new CompilationUnit()
unit.addSource(l0File)
unit.compile(Phases.CONVERSION)
// Run the common agent and sbatch generator without the Jenkins CPS plugin.
def methods = unit.AST.modules[0].methods.findAll {
    it.name in ['fatBuilderFiles', 'generateFatBuildSbatchScript', 'generateFatPrepareScript', 'escapeShellDoubleQuoted']
}.collect { sourceLines.subList(it.lineNumber - 1, it.lastLineNumber).join('\n') }
def binding = new Binding([
    LLM_ARTIFACTS_CREDENTIALS_ID: 'test-cred-id',
    SlurmConfig: [getOutputFilePath: { dir, suffix -> "${dir}/slurm-%j-${suffix}.out" }],
])
def generator = new GroovyShell(binding).parse(methods.join('\n').replace('@NonCPS', ''))

def renderAndObserve = { String pipIndexUrl ->
    File tmpDir = File.createTempDir('l0-fat-pip-test-', '')
    try {
        File bodyProbe = new File(tmpDir, 'test-fat_build_sbatch_body.sh')
        bodyProbe.setText('#!/bin/bash\nprintf "%s" "${PIP_INDEX_URL:-UNSET}"\n', 'UTF-8')
        bodyProbe.setExecutable(true)

        binding.env = [PIP_INDEX_URL: pipIndexUrl]
        def cluster = [fatBuilderArgs: '--nodes=1', scratchPath: tmpDir, homeDir: tmpDir]
        def dispatcher = [
            container: 'example.invalid#org/image:tag',
            path: "${tmpDir}/fat.sqsh",
            artifactPath: 'example/builds/1/TensorRT-LLM.tar.gz',
            fatNetrc: "${tmpDir}/netrc",
            preparePath: "${tmpDir}/test-prepare_container.sh",
        ]
        def files = generator.fatBuilderFiles(cluster, tmpDir.absolutePath, 'test', dispatcher,
            'TensorRT-LLM.tar.gz', "${tmpDir}/fetch_build_artifact.sh")

        File scriptFile = new File(tmpDir, 'test-fat_build_sbatch.sh')
        scriptFile.setText(files.find { it.remote == scriptFile.absolutePath }.text, 'UTF-8')
        File stdoutFile = new File(tmpDir, 'stdout.txt')
        File stderrFile = new File(tmpDir, 'stderr.txt')

        ProcessBuilder builder = new ProcessBuilder('/bin/bash', scriptFile.absolutePath)
        builder.environment().remove('PIP_INDEX_URL')
        builder.environment().remove('BASH_ENV')
        builder.redirectOutput(stdoutFile)
        builder.redirectError(stderrFile)
        Process proc = builder.start()
        if (!proc.waitFor(30, TimeUnit.SECONDS)) {
            proc.destroyForcibly()
            proc.waitFor(5, TimeUnit.SECONDS)
            throw new AssertionError('fat_build_sbatch.sh timed out')
        }
        int exitCode = proc.exitValue()
        if (exitCode != 0) {
            throw new AssertionError(
                "fat_build_sbatch.sh exited ${exitCode}: ${stderrFile.getText('UTF-8')}"
            )
        }
        return stdoutFile.getText('UTF-8')
    } finally {
        tmpDir.deleteDir()
    }
}

String dummyIndex = 'https://mirror.example/simple?q=$HOME&a="b"`id`\\x'
assert renderAndObserve(dummyIndex) == dummyIndex
println('PASS: the builder forwards the configured PIP_INDEX_URL')

String observedEmpty = renderAndObserve('')
assert observedEmpty == 'UNSET' : "empty control: expected UNSET, got ${observedEmpty}"
println('PASS: empty PIP_INDEX_URL control observed UNSET')
