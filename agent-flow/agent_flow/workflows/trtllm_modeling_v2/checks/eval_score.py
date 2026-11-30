# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A ``trtllm-eval`` score held to its threshold: how a stated disaggregated deployment is judged.

The served disagg gate (``checks/disagg.py``) runs ``trtllm-eval`` through the deployment's
proxy. It runs it under the test's protocol, its ``evaluator_kwargs`` as ``trtllm-eval``
flags (:func:`eval_arguments`), reads the score the evaluator prints (:func:`parse_eval_score`)
and holds it to the threshold the tree's ``accuracy_core`` holds the same references row to
(:func:`hypothesis_threshold`), so a score passes here exactly when it passes the e2e test.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping

#: The tree's accuracy tasks: each states its hypothesis test's constants as class attributes.
ACCURACY_CORE = "tests/integration/defs/accuracy/accuracy_core.py"
_TEST_CONSTANTS = ("ALPHA", "SIGMA", "NUM_SAMPLES", "HIGHER_IS_BETTER")

# ``lm-eval <task> <filter> accuracy: 90.67`` and ``lm-eval <task> average accuracy: 90.67``,
# the two shapes ``tensorrt_llm/evaluate/lm_eval.py`` prints at the end of a run.
_LM_EVAL_SCORE = re.compile(r"lm-eval\s+\S+\s+.*?accuracy:\s*([0-9]+(?:\.[0-9]+)?)")
# ``MMLU weighted average accuracy: 74.98 (14042)``: MMLU does not go through lm-eval.
_MMLU_SCORE = re.compile(r"MMLU weighted average accuracy:\s*([0-9]+(?:\.[0-9]+)?)")
#: A line that may carry a benchmark's score: a metric's name, then a number.
_SCORE_LIKE = re.compile(r"(?i)\b(accuracy|score|rouge\w*|exact_match|f1|pass@\d+|bleu)\b[^\n]*?\d")
#: How many of those lines a verdict quotes, the last ones printed.
SCORE_LINES = 8


@dataclass(frozen=True)
class Threshold:
    """What ``accuracy_core``'s hypothesis test holds a reference score to."""

    value: float
    reference: float
    alpha: float
    sigma: float
    samples: int
    higher_is_better: bool = True
    explicit: bool = False

    def describe(self) -> str:
        """``accuracy_core hypothesis test: reference 89.84, alpha 0.05, sigma 50, n=1319``."""
        if self.explicit:
            return (
                f"accuracy_core explicit threshold: {self.value:.4f} "
                f"(reference {self.reference:.4f})"
            )
        return (
            f"accuracy_core hypothesis test: reference {self.reference:.4f}, alpha {self.alpha:g}, "
            f"sigma {self.sigma:g}, n={self.samples}"
        )

    def holds(self, measured: float) -> bool:
        return measured >= self.value if self.higher_is_better else measured <= self.value


def task_constants(repo: str | Path, task: str) -> dict[str, Any]:
    """The test constants class ``task`` of the tree's ``accuracy_core`` states; ``{}`` if unread.

    Read from the source, nothing imported: the orchestrator's interpreter has no engine.
    """
    try:
        tree = ast.parse((Path(repo) / ACCURACY_CORE).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}
    found: dict[str, Any] = {}
    for node in tree.body:
        if not (isinstance(node, ast.ClassDef) and node.name == task):
            continue
        for item in node.body:
            if isinstance(item, ast.Assign) and len(item.targets) == 1:
                name = getattr(item.targets[0], "id", "")
                if name in _TEST_CONSTANTS:
                    try:
                        found[name] = ast.literal_eval(item.value)
                    except ValueError:
                        continue
    return found


def hypothesis_threshold(
    repo: str | Path,
    task: str,
    reference: float,
    *,
    row: Mapping[str, Any] | None = None,
) -> Threshold | None:
    """The threshold ``accuracy_core`` gives ``reference`` for its task ``task``; ``None`` if unknown.

    Honors per-row overrides from ``row`` (``threshold``, ``alpha``, ``sigma``, ``num_samples``,
    ``higher_is_better``), matching ``accuracy_core.get_hypothesis_testing_params``.
    """
    constants = task_constants(repo, task)
    overrides = row or {}
    higher = bool(overrides.get("higher_is_better", constants.get("HIGHER_IS_BETTER", True)))
    if overrides.get("threshold") is not None:
        try:
            explicit_value = float(overrides["threshold"])
            alpha = float(overrides.get("alpha", constants.get("ALPHA", 0.05)))
            sigma = float(overrides.get("sigma", constants.get("SIGMA", 0.0)))
            samples = int(overrides.get("num_samples", constants.get("NUM_SAMPLES", 1)))
        except (TypeError, ValueError):
            return None
        return Threshold(explicit_value, reference, alpha, sigma, samples, higher, explicit=True)
    try:
        alpha = float(overrides.get("alpha", constants["ALPHA"]))
        sigma = float(overrides.get("sigma", constants["SIGMA"]))
        samples = int(overrides.get("num_samples", constants["NUM_SAMPLES"]))
    except (KeyError, TypeError, ValueError):
        return None
    if not 0.0 < alpha < 1.0 or samples < 1:
        return None
    shift = NormalDist().inv_cdf(alpha) * math.sqrt(2.0 * sigma**2 / samples)
    value = reference + shift if higher else reference - shift
    return Threshold(value, reference, alpha, sigma, samples, higher)


def eval_arguments(evaluator_kwargs: Mapping[str, Any] | None) -> list[str]:
    """``trtllm-eval``'s flags for ``accuracy.evaluator_kwargs``, the protocol ``accuracy_core`` passes.

    A true value is ``--name``, a false one is left out, a mapping or a list is
    ``--name <JSON>``, anything else ``--name <value>``. A key ``trtllm-eval`` does not
    take fails the run, which the verdict then says.
    """
    out: list[str] = []
    for name, value in (evaluator_kwargs or {}).items():
        if value is None or value is False:
            continue
        if value is True:
            out.append(f"--{name}")
        elif isinstance(value, (Mapping, list, tuple)):
            out += [f"--{name}", json.dumps(value, sort_keys=True)]
        else:
            out += [f"--{name}", str(value)]
    return out


def parse_eval_score(output: str) -> float | None:
    """The final score a ``trtllm-eval`` run printed; ``None`` when it printed none.

    MMLU prints its own weighted average; everything else comes through lm-eval. The
    **last** match wins: a long run also prints partial-score estimates.
    """
    for compiled in (_MMLU_SCORE, _LM_EVAL_SCORE):
        for match in reversed(list(compiled.finditer(output))):
            try:
                return float(match.group(1))
            except (IndexError, TypeError, ValueError):
                continue
    return None


def score_lines(output: str, limit: int = SCORE_LINES) -> list[str]:
    """The last ``limit`` distinct lines of ``output`` that look like a score, oldest first."""
    seen: list[str] = []
    for line in reversed(output.splitlines()):
        text = line.strip()[:240]
        if text and _SCORE_LIKE.search(text) and text not in seen:
            seen.append(text)
            if len(seen) == limit:
                break
    return seen[::-1]


def judge_score(
    output: str,
    threshold: Threshold | None,
    *,
    benchmark: str = "",
    said: str = "measured",
    measured_override: float | None = None,
) -> dict[str, Any]:
    """A verdict's fields for a ``trtllm-eval`` run's ``output``: its score against ``threshold``.

    The detail opens with ``said``. Prefers ``measured_override`` (full-precision structured score
    emitted by ``disagg_driver``) over log-parsed text when available. A run that produced no
    score, or a benchmark whose test constants ``accuracy_core`` does not state, does not pass.
    """
    measured = (
        float(measured_override)
        if isinstance(measured_override, (int, float)) and not isinstance(measured_override, bool)
        else parse_eval_score(output)
    )
    if measured is None:
        lines = score_lines(output)
        printed = (
            "; the lines it printed that look like a score:\n" + "\n".join(f"  {x}" for x in lines)
            if lines
            else "; it printed no line that looks like a score"
        )
        return dict(
            passed=False,
            detail="trtllm-eval printed no score in a form this gate reads (lm-eval's "
            f"`accuracy:` line or MMLU's weighted average){printed}",
        )
    if threshold is None:
        return dict(
            passed=False,
            detail=f"{said} {measured:.4f}, but {ACCURACY_CORE} states no hypothesis test "
            f"constants for {benchmark or 'this benchmark'}. A threshold that cannot be "
            "computed is not a pass",
            measured=measured,
        )
    passed = threshold.holds(measured)
    return dict(
        passed=passed,
        detail=f"{said} {measured:.4f} {'passes' if passed else 'misses'} the threshold "
        f"{threshold.value:.4f} ({threshold.describe()})",
        measured=measured,
        floor=threshold.value,
        samples=threshold.samples,
        floor_rule=threshold.describe(),
    )


__all__ = [
    "ACCURACY_CORE",
    "Threshold",
    "eval_arguments",
    "hypothesis_threshold",
    "judge_score",
    "parse_eval_score",
    "score_lines",
    "task_constants",
]
