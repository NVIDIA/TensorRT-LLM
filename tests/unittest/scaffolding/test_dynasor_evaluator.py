# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import re
import sys
import types
from unittest import mock

import pytest

pytestmark = pytest.mark.cpu_only


def _import_strip_string():
    stubs: dict[str, types.ModuleType] = {}
    if importlib.util.find_spec("regex") is None:
        stubs["regex"] = re
    if importlib.util.find_spec("latex2sympy2") is None:
        latex_mod = types.ModuleType("latex2sympy2")
        latex_mod.latex2sympy = lambda x: x
        stubs["latex2sympy2"] = latex_mod
    if importlib.util.find_spec("sympy") is None:
        sympy_mod = types.ModuleType("sympy")
        sympy_mod.N = lambda x: x
        sympy_mod.simplify = lambda x: x
        sympy_parsing = types.ModuleType("sympy.parsing")
        sympy_latex = types.ModuleType("sympy.parsing.latex")
        sympy_latex.parse_latex = lambda x: x
        sympy_parser = types.ModuleType("sympy.parsing.sympy_parser")
        sympy_parser.parse_expr = lambda x: x
        stubs["sympy"] = sympy_mod
        stubs["sympy.parsing"] = sympy_parsing
        stubs["sympy.parsing.latex"] = sympy_latex
        stubs["sympy.parsing.sympy_parser"] = sympy_parser
    if importlib.util.find_spec("word2number") is None:
        w2n_pkg = types.ModuleType("word2number")
        w2n_mod = types.ModuleType("word2number.w2n")
        w2n_mod.word_to_num = lambda x: x
        stubs["word2number"] = w2n_pkg
        stubs["word2number.w2n"] = w2n_mod

    with mock.patch.dict(sys.modules, stubs):
        from tensorrt_llm.scaffolding.contrib.Dynasor.evaluator import (
            strip_string,
        )
        return strip_string


def test_strip_string_removes_quotes_and_preserves_primes() -> None:
    strip_string = _import_strip_string()
    assert strip_string("'42'") == "42"
    assert strip_string('"42"') == "42"
    assert strip_string("'3.5'") == "3.5"
    assert strip_string("f'(x)") == "f'(x)"
    assert strip_string("x'") == "x'"
    assert strip_string('1"2') == "12"
