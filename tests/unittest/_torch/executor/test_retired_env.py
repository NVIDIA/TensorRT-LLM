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
"""``tensorrt_llm._torch.retired_env``: one error for retired environment variables.

The module is loaded from its file (it uses the standard library only), so the test runs
without the package's compiled parts.
"""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[4]
_SPEC = importlib.util.spec_from_file_location(
    "_retired_env_under_test", _ROOT / "tensorrt_llm/_torch/retired_env.py"
)
retired_env = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(retired_env)

RETIRED = {"OLD_A": "NEW_X=1", "OLD_B": "NEW_X=<list>"}
PREFIXES = {"OLD_LEVER_": "NEW_Y=on"}


def test_nothing_set_passes():
    retired_env.check_retired_env(RETIRED, {}, PREFIXES)
    retired_env.check_retired_env(RETIRED, {"NEW_X": "1", "OTHER": "1"}, PREFIXES)
    assert retired_env.retired_env_set(RETIRED, {"NEW_X": "1"}, PREFIXES) == []


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_an_empty_value_is_unset(value):
    environ = {"OLD_A": value, "OLD_LEVER_Z": value}
    retired_env.check_retired_env(RETIRED, environ, PREFIXES)


@pytest.mark.parametrize("value", ["0", "1", "off", "anything"])
def test_any_non_empty_value_raises_and_names_the_replacement(value):
    with pytest.raises(retired_env.RetiredEnvError) as err:
        retired_env.check_retired_env(RETIRED, {"OLD_A": value}, context="[tag]")
    assert str(err.value) == (
        "[tag] retired environment variables are set: OLD_A is retired: use NEW_X=1"
    )
    assert isinstance(err.value, ValueError)


def test_every_set_name_is_listed_sorted_with_its_replacement():
    environ = {"OLD_LEVER_Q": "on", "OLD_B": "8", "OLD_A": "1", "NEW_X": "1"}
    assert retired_env.retired_env_set(RETIRED, environ, PREFIXES) == [
        ("OLD_A", "NEW_X=1"),
        ("OLD_B", "NEW_X=<list>"),
        ("OLD_LEVER_Q", "NEW_Y=on"),
    ]
    with pytest.raises(retired_env.RetiredEnvError) as err:
        retired_env.check_retired_env(RETIRED, environ, PREFIXES)
    assert str(err.value) == (
        "retired environment variables are set: OLD_A is retired: use NEW_X=1; "
        "OLD_B is retired: use NEW_X=<list>; OLD_LEVER_Q is retired: use NEW_Y=on"
    )


def test_the_process_environment_is_the_default(monkeypatch):
    monkeypatch.delenv("OLD_A", raising=False)
    retired_env.check_retired_env(RETIRED)
    monkeypatch.setenv("OLD_A", "1")
    with pytest.raises(retired_env.RetiredEnvError, match="OLD_A is retired"):
        retired_env.check_retired_env(RETIRED)
