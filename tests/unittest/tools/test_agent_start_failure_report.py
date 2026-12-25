# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Source checks for the report of a stage that fails before its body starts.

A stage that uploads its results on its agent has no result if its body does not
start. The multi-attempt loop then reports the stage from the parent agent. These
checks read jenkins/L0_Test.groovy as text. They do not run Groovy.
"""

import re
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
L0_TEST = (REPO_ROOT / "jenkins" / "L0_Test.groovy").read_text()

REPORT = "uploadAgentStartFailureResult("
REPORT_INFRA = "uploadAgentStartFailureResult(pipeline, stageName, attemptTag, c)"
REPORT_USER = "uploadAgentStartFailureResult(pipeline, stageName, attemptTag, e)"
REPORT_GATE = "if (needsAgentStartReport) {"
NEEDS_REPORT = "boolean needsAgentStartReport = reportsAgentStartFailure && !attemptPlacementContext.runnerStarted"
INTERRUPTION_EXIT = "if (c instanceof PipelineInterruption) throw e"
USER_BRANCH = "if (!(c instanceof InfraFailure)) {"
OPTION = "reportAgentStartFailure"


def _function_body(source: str, name: str) -> str:
    """Return the text of a top-level Groovy function.

    The function ends at the first closing brace in column 0.
    """
    start = source.index(f"\ndef {name}(")
    return source[start : source.index("\n}\n", start) + 3]


def _code(source: str) -> str:
    """Return the source without the lines that are only a comment."""
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("//"))


class AgentStartFailureReportTest(unittest.TestCase):
    def _retry_function(self) -> tuple[str, str, str]:
        """Return the retry function, its text before the multi-attempt loop, and that loop.

        The text has no comment lines. The text before the loop holds the DEBUG_MODE path
        and the loop for a single attempt.
        """
        body = _code(_function_body(L0_TEST, "runKubernetesPodWithInfraRetry"))
        loop_start = re.search(r"^ +\w+ attempt = 0$", body, re.MULTILINE)
        self.assertIsNotNone(
            loop_start, "The multi-attempt loop must start with the declaration of 'attempt'."
        )
        return body, body[: loop_start.start()], body[loop_start.start() :]

    def _index(self, text: str, part: str, start: int = 0) -> int:
        """Return the position of a part of the source, and fail with its text if it is absent."""
        self.assertIn(part, text[start:])
        return text.index(part, start)

    def test_report_runs_on_the_parent_agent_as_a_final_attempt(self) -> None:
        body = _function_body(L0_TEST, "uploadAgentStartFailureResult")

        # The report has a directory of its own, thus its cleanup removes only its files.
        # The directory is outside the workspace, thus the workspace cleanup of a
        # different stage does not remove it.
        self.assertIn('dir("${pwd(tmp: true)}/agent-start-${resultStage}${postTag}")', body)
        # The failure is not an interruption, thus the report makes the entry.
        self.assertIn(
            "cacheErrorAndUploadResult(pipeline, resultStage, { throw failure }, {}, true,", body
        )
        # Final attempt, no retry context, no checkpoint deferral, no timeout result.
        self.assertIn("postTag, true, null, false, false)", body)
        # A failure of the report must not replace the failure of the stage.
        self.assertIn("preservePrimaryFailure(failure) {", body)
        self.assertIn("if (!reportError.is(failure)) throw reportError", body)

    def test_loop_is_the_only_reporter_before_the_stage_body(self) -> None:
        _, before_loop, loop = self._retry_function()

        # The loop has one launch. The launch makes no report of its own. A report from the
        # launch gives one failure two reports with the same key.
        self.assertEqual(loop.count("launchKubernetesStagePod("), 1)
        launch_start = self._index(loop, "launchKubernetesStagePod(")
        launch = loop[
            launch_start : self._index(
                loop, "attemptPlacementContext.runnerStarted = true", launch_start
            )
        ]
        self.assertIn("[placementContext: attemptPlacementContext, reportFailure: false]", launch)
        # The launch reads these options only for its own report.
        for option in ("postTag", "isFinalAttempt", "retryContext"):
            self.assertNotIn(option, launch)

        # The launch reports a node policy failure unless the caller sets reportFailure to false.
        launch_function = _function_body(L0_TEST, "launchKubernetesStagePod")
        self.assertIn("if (opts.reportFailure != false) {", launch_function)
        self.assertIn('dir("node-policy-${resultStage}${postTag}")', launch_function)

        # The DEBUG_MODE path and the loop for a single attempt keep the report of the launch.
        self.assertNotIn("reportFailure", before_loop)
        self.assertNotIn(REPORT, before_loop)
        self.assertIn(
            'launchKubernetesStagePod(pipeline, podSpec, containerName, stageName, { runner("", true, null) })',
            before_loop,
        )
        self.assertIn('postTag: "-node-policy-launch-${launchAttempt}"', before_loop)

    def test_only_a_final_failure_before_the_stage_body_gets_a_report(self) -> None:
        body, _, loop = self._retry_function()

        self.assertIn(
            "boolean reportsAgentStartFailure = opts.reportAgentStartFailure != false", body
        )

        # Each attempt has its own state. The catch block reads the state, thus the
        # declarations are in the loop and above the try.
        per_attempt = loop[self._index(loop, "while (true) {") : self._index(loop, "try {")]
        self.assertIn("Map attemptPlacementContext = [runnerStarted: false]", per_attempt)
        self.assertIn('def attemptTag = (attempt == 1) ? "" : "-pod-${attempt}"', per_attempt)
        self.assertEqual(loop.count("def attemptTag"), 1)
        self.assertRegex(
            loop,
            r"attemptPlacementContext\.runnerStarted = true\n\s+runner\(attemptTag, isFinalAttempt, retryContext\)",
        )

        # A cancellation leaves the catch block before the decision and before each report.
        self.assertEqual(loop.count("boolean needsAgentStartReport"), 1)
        interruption_exit = self._index(loop, INTERRUPTION_EXIT)
        needs_report = self._index(loop, NEEDS_REPORT)
        user_branch_start = self._index(loop, USER_BRANCH)
        self.assertLess(interruption_exit, needs_report)
        self.assertLess(needs_report, user_branch_start)
        self.assertLess(interruption_exit, self._index(loop, REPORT))

        # Three failures are final: a user failure, a failure with no retry left, and a failure
        # with no time for a retry. Each one has a report before its throw. The file has
        # one more occurrence of the name, in the definition of the function.
        self.assertEqual(loop.count(REPORT), 3)
        self.assertEqual(_code(L0_TEST).count(REPORT), 4)
        after_interruption_exit = loop[interruption_exit + len(INTERRUPTION_EXIT) :]
        self.assertEqual(
            len(re.findall(r"^\s+throw \w+$", after_interruption_exit, re.MULTILINE)), 3
        )

        # The loop does not retry a user failure. The report gets the exception that the branch throws.
        infra_part_start = self._index(
            loop, "rememberAvoidedKubernetesHostNodes(", user_branch_start
        )
        user_branch = loop[user_branch_start:infra_part_start]
        self.assertEqual(loop.count(REPORT_USER), 1)
        self.assertNotIn(REPORT_INFRA, user_branch)
        self.assertRegex(
            user_branch,
            r'not retrying\. Exception: \$\{e\.toString\(\)\}"\n\s+'
            + re.escape(REPORT_GATE)
            + r"\n\s+"
            + re.escape(REPORT_USER)
            + r"\n\s+\}\n\s+throw e\n\s+\}\n",
        )

        # Each final infrastructure branch reports the InfraFailure that it throws. The check
        # goes from the condition of the branch to its throw.
        infra_part = loop[infra_part_start:]
        self.assertEqual(loop.count(REPORT_INFRA), 2)
        self.assertNotIn(REPORT_USER, infra_part)
        for condition in ("if (attempt > effectiveMax) {", "if (!hasBudgetForInfraRetry("):
            self.assertEqual(infra_part.count(condition), 1)
            branch = infra_part[self._index(infra_part, condition) + len(condition) :]
            branch = branch[: self._index(branch, "throw c") + len("throw c")]
            self.assertEqual(branch.count(REPORT_GATE), 1)
            # Only the message of the branch is between its condition and the report.
            self.assertRegex(
                branch[: branch.index(REPORT_GATE)],
                r'\A[^\n]*\n(?:\s*(?:echo "|")[^\n]*\n)+\s*\Z',
            )
            self.assertRegex(
                branch,
                re.escape(REPORT_GATE)
                + r"\n\s+"
                + re.escape(REPORT_INFRA)
                + r"\n\s+\}\n\s+throw c\Z",
            )

        # A planned retry makes no report.
        self.assertNotIn(REPORT, loop[self._index(loop, "Will retry (attempt") :])

    def test_stage_with_a_report_outside_the_agent_opts_out(self) -> None:
        calls = re.findall(r"runKubernetesPodWithInfraRetry\((.*?), \{ attemptTag", L0_TEST)

        # The package sanity stage is the only stage that turns off the report. The code
        # has the name of the option two times: the read of the option, and this stage.
        package_sanity = [call for call in calls if "pipInstallSanitySpec" in call]
        self.assertEqual(len(package_sanity), 1)
        self.assertRegex(package_sanity[0], r"^\[[^\]\n]*\b" + OPTION + r": false\b")
        self.assertEqual(_code(L0_TEST).count(OPTION), 2)
        self.assertIn(OPTION + ": false", _function_body(L0_TEST, "runPackageSanityTest"))

        # The function has one caller. The caller wraps it in cacheErrorAndUploadResult,
        # which reports the stage.
        self.assertEqual(len(re.findall(r"(?<!def )runPackageSanityTest\(", _code(L0_TEST))), 1)
        self.assertRegex(
            L0_TEST,
            r"cacheErrorAndUploadResult\(pipeline, toStageName\(values\[0\], key\), \{\n\s+"
            r"runPackageSanityTest\([^)\n]*\)\n\s+\}, \{\}, true\)",
        )
