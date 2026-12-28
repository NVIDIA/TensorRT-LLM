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
import org.codehaus.groovy.ast.ASTNode
import org.codehaus.groovy.ast.CodeVisitorSupport
import org.codehaus.groovy.ast.MethodNode
import org.codehaus.groovy.ast.ModuleNode
import org.codehaus.groovy.ast.expr.MethodCallExpression
import org.codehaus.groovy.control.CompilationUnit
import org.codehaus.groovy.control.CompilerConfiguration
import org.codehaus.groovy.control.Phases

File l0File = new File(args.length > 0 ? args[0] : 'jenkins/L0_Test.groovy')
List<String> sourceLines = l0File.readLines('UTF-8')

String sliceNode(List<String> lines, ASTNode node) {
    int startLine = node.lineNumber - 1
    int endLine = node.lastLineNumber - 1
    int startCol = node.columnNumber - 1
    int endCol = node.lastColumnNumber - 1
    if (startLine == endLine) {
        return lines[startLine].substring(startCol, endCol)
    }
    List<String> parts = [lines[startLine].substring(startCol)]
    for (int idx = startLine + 1; idx < endLine; idx++) {
        parts << lines[idx]
    }
    parts << lines[endLine].substring(0, endCol)
    return parts.join('\n')
}

CompilationUnit unit = new CompilationUnit(new CompilerConfiguration())
unit.addSource(l0File)
unit.compile(Phases.CONVERSION)
ModuleNode moduleNode = unit.getAST().getModules()[0]
Map<String, MethodNode> methodsByName = moduleNode.getMethods().collectEntries { MethodNode method ->
    [(method.name): method]
}

MethodNode generatorMethod = methodsByName['generateFatBuildSbatchScript']
assert generatorMethod != null : 'generateFatBuildSbatchScript not found in L0_Test.groovy'
MethodNode escapeMethod = methodsByName['escapeShellDoubleQuoted']

String generatorSource = [
    '@interface NonCPS {}', // The standalone test does not load Jenkins plugins.
    escapeMethod ? sliceNode(sourceLines, escapeMethod) : '',
    sliceNode(sourceLines, generatorMethod),
].findAll { String chunk -> !chunk.isEmpty() }.join('\n\n')

def singleCall = { String callerName, String calleeName ->
    MethodNode callerMethod = methodsByName[callerName]
    assert callerMethod != null : "${callerName} not found in L0_Test.groovy"
    List<MethodCallExpression> calls = []
    CodeVisitorSupport finder = new CodeVisitorSupport() {
        @Override
        void visitMethodCallExpression(MethodCallExpression call) {
            if (call.methodAsString == calleeName) {
                calls << call
            }
            super.visitMethodCallExpression(call)
        }
    }
    callerMethod.code.visit(finder)
    assert calls.size() == 1 : "${callerName}: expected 1 ${calleeName} call, found ${calls.size()}"
    return calls[0]
}

// Follow the config directory through both entry points and the shared builder.
def configArgument = { String caller, String callee ->
    def call = singleCall(caller, callee)
    int index = methodsByName[callee].parameters.findIndexOf { it.name == 'enrootConfigDir' }
    assert index >= 0 : "${callee} has no enrootConfigDir parameter"
    return call.arguments.expressions[index].text
}
assert configArgument('runLLMTestlistWithAgent', 'prepareDispatcher') == 'enrootConfigDir'
assert configArgument('runLLMTestlistWithSbatch', 'prepareDispatcher') == 'enrootConfigDirNode'
assert configArgument('prepareDispatcher', 'fatBuilderFiles') == 'enrootConfigDir'
String callerExpr = sliceNode(sourceLines, singleCall('fatBuilderFiles', 'generateFatBuildSbatchScript'))

def renderAndObserve = { String pipIndexUrl, boolean agent ->
    File tmpDir = File.createTempDir('l0-fat-pip-test-', '')
    try {
        File config = new File(tmpDir, agent ? 'enroot-config-node' : 'job/enroot-config')
        assert config.mkdirs()
        new File(config, '.credentials').text = 'test registry entry'
        File bodyProbe = new File(tmpDir, 'fat_build_body_probe.sh')
        bodyProbe.setText('''#!/bin/bash
set -eu
test "$ENROOT_CONFIG_PATH" = "$EXPECTED_CONFIG"
test -s "$ENROOT_CONFIG_PATH/.credentials"
printf "%s" "${PIP_INDEX_URL:-UNSET}"
''', 'UTF-8')
        bodyProbe.setExecutable(true)

        Binding binding = new Binding([
            env: [PIP_INDEX_URL: pipIndexUrl],
            enrootConfigDir: config.absolutePath,
            fatBuildLogPath: new File(tmpDir, 'fat_build.log').absolutePath,
            cluster: [fatBuilderArgs: '--nodes=1', scratchPath: tmpDir.absolutePath],
            dispatcher: [
                container: 'example.invalid#org/image:tag',
                path: new File(tmpDir, 'fat.sqsh').absolutePath,
                artifactPath: 'example/builds/1/TensorRT-LLM.tar.gz',
                fatNetrc: new File(tmpDir, 'netrc').absolutePath,
            ],
            scriptFatBuildPathNode: new File(tmpDir, 'fat_build_inline.sh').absolutePath,
            tarName: 'TensorRT-LLM.tar.gz',
            scriptFetchHelperPathNode: new File(tmpDir, 'fetch_build_artifact.sh').absolutePath,
            scriptFatBuildBodyPathNode: bodyProbe.absolutePath,
            LLM_ARTIFACTS_CREDENTIALS_ID: 'test-cred-id',
        ])
        String scriptContent = new GroovyShell(binding).evaluate(
            "${generatorSource}\n\n${callerExpr}"
        ).toString()

        File scriptFile = new File(tmpDir, 'fat_build_sbatch.sh')
        scriptFile.setText(scriptContent, 'UTF-8')
        File stdoutFile = new File(tmpDir, 'stdout.txt')
        File stderrFile = new File(tmpDir, 'stderr.txt')

        ProcessBuilder builder = new ProcessBuilder('/bin/bash', scriptFile.absolutePath)
        builder.environment().remove('PIP_INDEX_URL')
        builder.environment().remove('BASH_ENV')
        builder.environment().put('ENROOT_CONFIG_PATH', 'unused-default')
        builder.environment().put('EXPECTED_CONFIG', config.absolutePath)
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
[true, false].each { boolean agent ->
    String observed = renderAndObserve(dummyIndex, agent)
    assert observed == dummyIndex : "shared builder: expected ${dummyIndex}, got ${observed}"
    println("PASS: ${agent ? 'agent' : 'sbatch'} forwarded ENROOT_CONFIG_PATH and PIP_INDEX_URL")
}

String observedEmpty = renderAndObserve('', false)
assert observedEmpty == 'UNSET' : "empty control: expected UNSET, got ${observedEmpty}"
println('PASS: empty PIP_INDEX_URL control observed UNSET')
