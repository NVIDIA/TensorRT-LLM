# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_llm.scaffolding.contrib.Dynasor.evaluator import strip_string

pytestmark = pytest.mark.cpu_only


def test_strip_string_removes_quotes() -> None:
    assert strip_string("'42'") == "42"
    assert strip_string('"42"') == "42"
    assert strip_string("'3.5'") == "3.5"
