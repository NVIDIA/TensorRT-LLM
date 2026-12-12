# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the tree's accuracy tests of a family score GSM8K, read from their source.

``intake derive`` gives a new checkpoint the evaluation settings its family's own
accuracy tests use (:func:`family_recipes`), so the generated e2e test does not
score it under another protocol than the references row was measured with.
Nothing is imported or run: each test module's literal assignments (the module's
and its classes') and its ``mocker.patch`` calls on ``GSM8K`` are read with
:mod:`ast`, and a value written any other way is not seen.

A recipe has the evaluator's keyword arguments a test passes
(``extra_evaluator_kwargs``: the chat template, multi-turn few-shot, the
template's own keyword arguments) and what a test patches into the task itself:
``GSM8K.MAX_OUTPUT_LEN`` and ``GSM8K.EVALUATE_KWARGS``'s ``scores_filter``. The
generated test carries the first and not the second, so derive writes the first
into the spec and reports the second.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

#: Where the tree's Modeling V2 accuracy tests are, one directory per family.
ACCURACY_TESTS_DIR = "tests/integration/defs/accuracy/modeling_v2"
#: The evaluator keyword arguments derive copies into ``accuracy.evaluator_kwargs``.
COPIED_KWARGS = ("apply_chat_template", "fewshot_as_multiturn", "chat_template_kwargs")
#: The names a test binds its evaluator keyword arguments to.
_KWARGS_NAMES = ("extra_evaluator_kwargs", "EXTRA_EVALUATOR_KWARGS")
#: The names a test binds its output budget to, before patching it into the task.
_BUDGET_NAMES = ("GSM8K_MAX_OUTPUT_LEN",)


@dataclass(frozen=True)
class Recipe:
    """How one accuracy test module scores GSM8K.

    Attributes:
        source: The module, relative to the checkout.
        evaluator_kwargs: The keyword arguments it passes to the evaluator.
        max_output_len: The ``GSM8K.MAX_OUTPUT_LEN`` it patches in; ``None`` when none.
        scores_filter: The ``scores_filter`` it patches into ``GSM8K.EVALUATE_KWARGS``.
    """

    source: str
    evaluator_kwargs: dict[str, Any] = field(default_factory=dict)
    max_output_len: int | None = None
    scores_filter: str | None = None

    @property
    def copied(self) -> dict[str, Any]:
        """What of ``evaluator_kwargs`` the generated e2e test carries (:data:`COPIED_KWARGS`)."""
        return {k: v for k, v in self.evaluator_kwargs.items() if k in COPIED_KWARGS}


def _literal(node: ast.AST | None, names: Mapping[str, Any]) -> Any:
    """``node``'s value when it is a literal, ``dict(...)`` of literals or a module-level name; else ``None``."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return names.get(node.attr) if node.value.id in ("self", "cls") else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and not node.args
    ):
        out = {}
        for keyword in node.keywords:
            value = _literal(keyword.value, names)
            if keyword.arg is None or value is None:
                return None
            out[keyword.arg] = value
        return out
    if isinstance(node, ast.Dict):
        out = {}
        for key, value in zip(node.keys, node.values):
            key_value, item = _literal(key, names), _literal(value, names)
            if not isinstance(key_value, str) or item is None:
                return None
            out[key_value] = item
        return out
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def _bindings(tree: ast.Module) -> dict[str, Any]:
    """The literal values the module and its classes bind to a name, by name; the last wins.

    Only the module's and its classes' own statements: a function's locals are not a recipe.
    """
    names: dict[str, Any] = {}
    statements = list(tree.body)
    statements += [s for node in tree.body if isinstance(node, ast.ClassDef) for s in node.body]
    for node in statements:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                value = _literal(node.value, names)
                if value is not None:
                    names[target.id] = value
    return names


def _gsm8k_target(node: ast.AST) -> str | None:
    """``"MAX_OUTPUT_LEN"`` or ``"EVALUATE_KWARGS"`` when ``node`` names that attribute of ``GSM8K``."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == "GSM8K":
            return node.attr
    return None


def read_recipe(path: Path, repo: Path) -> Recipe | None:
    """How the module at ``path`` scores GSM8K; ``None`` when it never does or cannot be read.

    A module scores GSM8K when it calls ``GSM8K(...)`` or patches the task; one that
    does with none of the settings below scores it with accuracy_core's defaults.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError, ValueError):
        return None
    names = _bindings(tree)
    kwargs: dict[str, Any] = {}
    for name in _KWARGS_NAMES:
        if isinstance(names.get(name), dict):
            kwargs = dict(names[name])
    budget = next((names[n] for n in _BUDGET_NAMES if isinstance(names.get(n), int)), None)
    scores_filter = None
    scores = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "GSM8K":
            scores = True
        if not isinstance(node.func, ast.Attribute):
            continue
        args = node.args
        if node.func.attr == "object" and len(args) >= 3:
            # mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", <value>)
            if isinstance(args[0], ast.Name) and args[0].id == "GSM8K":
                scores = True
                if _literal(args[1], names) == "MAX_OUTPUT_LEN":
                    value = _literal(args[2], names)
                    budget = value if isinstance(value, int) else budget
        elif node.func.attr == "dict" and len(args) >= 2:
            # mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": ...})
            if _gsm8k_target(args[0]) == "EVALUATE_KWARGS":
                scores = True
                value = _literal(args[1], names)
                if isinstance(value, dict) and isinstance(value.get("scores_filter"), str):
                    scores_filter = value["scores_filter"]
    if not scores:
        return None
    return Recipe(
        source=path.relative_to(repo).as_posix(),
        evaluator_kwargs=kwargs,
        max_output_len=budget,
        scores_filter=scores_filter,
    )


def routed_family(repo: str | Path, architecture: str) -> str:
    """The family whose ``routing.py`` in ``repo`` routes ``architecture``; ``""`` when none does.

    The same search preflight makes (``run/startup/preflight.resolve_target_identity``).
    """
    import re

    models = Path(repo) / "tensorrt_llm/_torch/modeling_v2/models"
    routed = re.compile(rf"^\s*@routes\([^)]*[\"']{re.escape(architecture)}[\"']", re.M)
    for routing in sorted(models.glob("*/routing.py")):
        try:
            if routed.search(routing.read_text(encoding="utf-8")):
                return routing.parent.name
        except (OSError, UnicodeError):
            continue
    return ""


def family_recipes(repo: str | Path, family: str) -> list[Recipe]:
    """How each of ``family``'s accuracy test modules in ``repo`` scores GSM8K, in path order."""
    root = Path(repo)
    directory = root / ACCURACY_TESTS_DIR / family
    if not family or not directory.is_dir():
        return []
    recipes = (read_recipe(path, root) for path in sorted(directory.rglob("test_*.py")))
    return [recipe for recipe in recipes if recipe is not None]


def hints(repo: str | Path, architecture: str) -> tuple[dict[str, Any], str, list[str]]:
    """What the family's own accuracy tests say for scoring a checkpoint of ``architecture``.

    The evaluator keyword arguments to copy, the test they came from (``""`` when
    none), and what the generated e2e test cannot carry, said for the report: a
    patched output budget or score filter, and tests that disagree. When the
    family's tests score GSM8K in different ways, nothing is copied.
    """
    family = routed_family(repo, architecture)
    recipes = family_recipes(repo, family)
    if not recipes:
        return {}, "", []
    said: list[str] = []
    kinds = {repr(sorted(r.copied.items())) for r in recipes}
    if len(kinds) > 1:
        said.append(
            f"{family}'s accuracy tests score GSM8K with different evaluator settings ("
            + "; ".join(f"`{r.source}`: {r.copied or 'none'}" for r in recipes)
            + "): set `accuracy.evaluator_kwargs` to the one the references row was measured with"
        )
        chosen: dict[str, Any] = {}
        source = ""
    else:
        chosen, source = dict(recipes[0].copied), recipes[0].source
    for r in recipes:
        patched = []
        if r.max_output_len is not None:
            patched.append(f"an output budget of {r.max_output_len} tokens")
        if r.scores_filter is not None:
            patched.append(f"the score filter `{r.scores_filter}`")
        if patched:
            said.append(
                f"`{r.source}` scores GSM8K with {' and '.join(patched)}, which the generated "
                "e2e test does not carry: it runs accuracy_core's defaults. Unless the references "
                "row was measured under those, make the core e2e a test of the tree "
                "(`verification.core.e2e.pytest`) that scores as that test does"
            )
    return chosen, source, said


__all__ = [
    "ACCURACY_TESTS_DIR",
    "COPIED_KWARGS",
    "Recipe",
    "family_recipes",
    "hints",
    "read_recipe",
    "routed_family",
]
