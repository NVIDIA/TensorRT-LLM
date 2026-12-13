# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Untimed source checks for narrow sparse-selection seams in production wheels."""

import ast
from collections.abc import Sequence


def statement(body: Sequence[ast.stmt], text: str) -> ast.stmt:
    """Find a unique direct statement with the expected operands."""
    matches = [node for node in body if ast.unparse(node) == text]
    if len(matches) != 1:
        raise ValueError(f"expected one {text!r}")
    return matches[0]


def branch(body: Sequence[ast.stmt], test: str) -> ast.If:
    """Find a unique direct branch for a verified decode predicate."""
    matches = [node for node in body if isinstance(node, ast.If) and ast.unparse(node.test) == test]
    if len(matches) != 1:
        raise ValueError(f"expected one branch for {test!r}")
    return matches[0]


def references_only(tree: ast.AST, names: set[str], *known: ast.AST) -> bool:
    """Allow only the verified bindings/reads, rejecting rebinds, aliases and in-place writes."""
    allowed = {node for root in known for node in ast.walk(root)}
    return all(
        node in allowed
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id in names)
        or (isinstance(node, ast.Attribute) and f".{node.attr}" in names)
    )
