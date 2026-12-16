# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import warnings

import pytest

from tensorrt_llm.evaluate.lm_eval_tasks.aime.utils import strip_string

pytestmark = pytest.mark.cpu_only


def test_aime_strip_string_removes_escaped_percent() -> None:
    assert strip_string(r"50\%") == "50"
    assert strip_string("50%") == "50%"
    assert strip_string(r"\frac{1}{2}") == r"\frac{1}{2}"


def test_aime_utils_has_no_syntax_warnings() -> None:
    utils_path = (
        Path(__file__).resolve().parents[3]
        / "tensorrt_llm"
        / "evaluate"
        / "lm_eval_tasks"
        / "aime"
        / "utils.py"
    )
    source = utils_path.read_text(encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", (SyntaxWarning, DeprecationWarning))
        compile(source, str(utils_path), "exec")
    assert not [
        w for w in caught
        if issubclass(w.category, (SyntaxWarning, DeprecationWarning))
    ]
