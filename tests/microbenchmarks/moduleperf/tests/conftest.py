# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest path setup for moduleperf's package-local CPU tests."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_MICROBENCHMARKS = Path(__file__).resolve().parents[2]
_REPO = _MICROBENCHMARKS.parents[1]
if str(_MICROBENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_MICROBENCHMARKS))


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu_only: test does not require a GPU")


@pytest.fixture
def production_source():
    """``source(path, qualname)``: a production function's source, read without importing it.

    ``qualname`` is ``function`` or ``Class.method``; skips when the modeling_v2 sources are absent.
    """

    def source(path: str, qualname: str) -> str:
        file = _REPO / path
        if not file.is_file():
            pytest.skip(f"{path} is not present")
        text = file.read_text(encoding="utf-8")
        node: ast.AST = ast.parse(text)
        for name in qualname.split("."):
            node = next(n for n in getattr(node, "body", []) if getattr(n, "name", None) == name)
        return ast.get_source_segment(text, node) or ""

    return source
