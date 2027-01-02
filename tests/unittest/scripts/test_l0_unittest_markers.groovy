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

import org.codehaus.groovy.ast.ModuleNode
import org.codehaus.groovy.ast.expr.BinaryExpression
import org.codehaus.groovy.ast.expr.ConstantExpression
import org.codehaus.groovy.ast.expr.DeclarationExpression
import org.codehaus.groovy.ast.expr.VariableExpression
import org.codehaus.groovy.ast.stmt.ExpressionStatement
import org.codehaus.groovy.control.CompilationUnit
import org.codehaus.groovy.control.Phases
import org.codehaus.groovy.syntax.Types

File pipeline = new File(args[0])
def unit = new CompilationUnit()
unit.addSource(pipeline)
unit.compile(Phases.CONVERSION)

def module = unit.AST.modules[0]
def lines = pipeline.readLines('UTF-8')
def methods = module.methods.findAll {
    it.name in ['getPytestBaseCommandLine', 'getMakoArgsFromStageName', 'isPostMergeStage', 'isCbtsStage']
}.collect { lines.subList(it.lineNumber - 1, it.lastLineNumber).join('\n') }
Map<String, Object> collectLiterals(ModuleNode module) {
    // Read literal values without running the Jenkins script. Its plain declarations
    // are locals of the script body and aren't visible to the extracted methods.
    def literals = [:]
    def locals = [] as Set
    module.statementBlock.statements.each { statement ->
        if (!(statement instanceof ExpressionStatement)) {
            return
        }
        def expression = statement.expression
        if (!(expression instanceof BinaryExpression) ||
            !(expression.leftExpression instanceof VariableExpression) ||
            !Types.isAssignment(expression.operation.type)) {
            return
        }
        def name = expression.leftExpression.name
        if (expression instanceof DeclarationExpression &&
            !expression.annotations.any { it.classNode.nameWithoutPackage == 'Field' }) {
            locals.add(name)
        } else if (!(name in locals)) {
            if (expression.operation.type == Types.ASSIGN &&
                expression.rightExpression instanceof ConstantExpression) {
                literals[name] = expression.rightExpression.value
            } else {
                // A compound assignment or runtime expression invalidates a previous literal.
                literals.remove(name)
            }
        }
    }
    literals
}

[
    ["X = 'old'; X = runtimeValue()", [:]],
    ["X = 'old'; X += 'suffix'", [:]],
    ["X = 'old'", [X: 'old']],
].each { source, expected ->
    def fixtureUnit = new CompilationUnit()
    fixtureUnit.addSource('LiteralFixture.groovy', source)
    fixtureUnit.compile(Phases.CONVERSION)
    assert collectLiterals(fixtureUnit.AST.modules[0]) == expected : source
}

def binding = new Binding(collectLiterals(module) + [
    TESTER_CORES: 4,
    TESTER_CPU_ONLY_CORES: 2,
    MODEL_CACHE_DIR: 'models',
    ENABLE_UPLOAD_TEST_RESULTS: false,
    testFilter: [:],
])
def builder = new GroovyShell(binding).parse(methods.join('\n'))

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
