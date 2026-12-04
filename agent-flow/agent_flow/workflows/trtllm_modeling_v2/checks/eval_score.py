# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A ``trtllm-eval`` score held to its threshold: how a stated disaggregated deployment is judged.

The served disagg gate (``checks/disagg.py``) runs ``trtllm-eval`` through the deployment's
proxy. It runs it under the test's protocol, its ``evaluator_kwargs`` as ``trtllm-eval``
flags (:func:`eval_arguments`), reads the score and sample count returned by the evaluator
and holds it to the threshold the tree's ``accuracy_core`` holds the same references row to
(:func:`hypothesis_threshold`), so a score passes here exactly when it passes the e2e test.
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping

#: The tree's accuracy tasks: each states its hypothesis test's constants as class attributes.
ACCURACY_CORE = "tests/integration/defs/accuracy/accuracy_core.py"
_TEST_CONSTANTS = ("ALPHA", "SIGMA", "NUM_SAMPLES", "HIGHER_IS_BETTER", "NUM_SUBJECTS")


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
    settings = {key.lower(): value for key, value in task_constants(repo, task).items()}
    settings.update(row or {})
    explicit = settings.get("threshold")
    try:
        alpha = float(settings.get("alpha", 0.05))
        sigma = float(settings.get("sigma", 50.0))
        samples = settings["num_samples"]
        higher = bool(settings.get("higher_is_better", True))
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
            raise ValueError(f"num_samples must be a positive integer, got {samples!r}")
        if not 0 < alpha < 1 or not math.isfinite(sigma) or sigma < 0:
            raise ValueError(
                f"expected 0 < alpha < 1 and finite sigma >= 0, got {alpha=}, {sigma=}"
            )
        if explicit is None:
            if "alpha" not in settings or "sigma" not in settings:
                return None
            shift = NormalDist().inv_cdf(alpha) * math.sqrt(2.0 * sigma**2 / samples)
            value = reference + shift if higher else reference - shift
        else:
            value = float(explicit)
        if not math.isfinite(value):
            raise ValueError("non-finite threshold")
    except KeyError:
        return None
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid threshold settings for {task}: {exc}") from exc
    return Threshold(value, reference, alpha, sigma, samples, higher, explicit=explicit is not None)


def _num_subjects(repo: str | Path, task: str) -> int:
    """How many subjects ``task`` applies its evaluator's ``num_samples`` limit to (1 if flat)."""
    subjects = task_constants(repo, task).get("NUM_SUBJECTS")
    if isinstance(subjects, int) and not isinstance(subjects, bool) and subjects > 1:
        return subjects
    return 1


def evaluator_num_samples(repo: str | Path, task: str, total_samples: int) -> int:
    """Convert a reference row's total sample count into the evaluator's ``--num_samples`` limit.

    Matches ``AccuracyTask.evaluator_num_samples`` (e.g. ``MMMU`` divides by ``NUM_SUBJECTS``).
    """
    subjects = _num_subjects(repo, task)
    if subjects == 1:
        return total_samples
    if total_samples != 1 and total_samples % subjects != 0:
        raise ValueError(
            f"{task} num_samples={total_samples} must split evenly across {subjects} subjects"
        )
    return max(total_samples // subjects, 1)


def total_num_samples(repo: str | Path, task: str, evaluator_samples: int) -> int:
    """Convert an explicit evaluator ``num_samples`` limit into total expected questions."""
    return evaluator_samples * _num_subjects(repo, task)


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


def judge_score(
    measured: float,
    threshold: Threshold | None,
    *,
    benchmark: str = "",
    said: str = "trtllm-eval measured",
) -> dict[str, Any]:
    """Hold the evaluator's unrounded score to the reference row's threshold."""
    if not math.isfinite(measured):
        return dict(passed=False, detail=f"{said} a non-finite score")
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
    "evaluator_num_samples",
    "hypothesis_threshold",
    "judge_score",
    "task_constants",
    "total_num_samples",
]
