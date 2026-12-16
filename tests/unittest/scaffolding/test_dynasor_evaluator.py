# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("regex")
pytest.importorskip("latex2sympy2")
pytest.importorskip("word2number")

from tensorrt_llm.scaffolding.contrib.Dynasor.evaluator import strip_string

pytestmark = pytest.mark.cpu_only


def test_strip_string_removes_quotes_and_preserves_primes() -> None:
    assert strip_string("'42'") == "42"
    assert strip_string('"42"') == "42"
    assert strip_string("'3.5'") == "3.5"
    assert strip_string("f'(x)") == "f'(x)"
    assert strip_string("x'") == "x'"
