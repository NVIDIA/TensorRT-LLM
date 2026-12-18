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
"""kv_pool/directory.py main(): an on / off (or few-valued) switch's env value it does not know stops the directory
at the start instead of being ignored (e.g. TRTLLM_KV_POOL_EARLY_SUPERSEDE=handoff on a head that knew only 1 ran
with the switch silently off, and every check passed). Every switch read through `_env_choice` refuses an unknown
value; the values it knows still set what they set."""

import inspect
import re

import pytest

from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd

pytestmark = pytest.mark.cpu_only

SWITCHES = sorted(
    set(re.findall(r'_env_choice\("(TRTLLM_KV_POOL_[A-Z_]+)"', inspect.getsource(kd.main)))
)


class _Built(Exception):
    """Raised in place of the server: main() got as far as a built directory."""

    def __init__(self, directory):
        super().__init__()
        self.directory = directory


def _start(tmp_path, monkeypatch):
    def server(directory, *args, **kwargs):
        raise _Built(directory)

    monkeypatch.setattr(kd, "DirectoryServer", server)
    with pytest.raises(_Built) as built:
        kd.main(["--address-file", str(tmp_path / "dir.addr"), "--record", "off"])
    return built.value.directory


def test_the_switches_read_strictly_include_the_ones_recipes_set():
    for env in (
        "TRTLLM_KV_POOL_EARLY_SUPERSEDE",
        "TRTLLM_KV_POOL_KEEP_ANCHOR",
        "TRTLLM_KV_POOL_LOAD_IS_MOVE",
        "TRTLLM_KV_POOL_HOME_LAST_TAKER",
        "TRTLLM_KV_POOL_KEEP_FLOW",
        "TRTLLM_KV_POOL_KEEP_SUPERSEDED",
        "TRTLLM_KV_POOL_DIR_PRIORITY",
        "TRTLLM_KV_POOL_DIR_BATCH_FRAMES",
    ):
        assert env in SWITCHES
    assert len(SWITCHES) >= 30


@pytest.mark.parametrize("env", SWITCHES)
def test_an_unknown_value_stops_the_directory(env, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(env, "true")
    with pytest.raises(SystemExit):
        kd.main(["--address-file", str(tmp_path / "dir.addr"), "--record", "off"])
    assert f"{env}='true'" in capsys.readouterr().err and not (tmp_path / "dir.addr").exists()


@pytest.mark.parametrize(
    "value,mode", [("handoff", "handoff"), ("1", True), ("0", False), ("", False)]
)
def test_early_supersede_s_known_values_set_their_mode(value, mode, monkeypatch, tmp_path):
    monkeypatch.setenv("TRTLLM_KV_POOL_EARLY_SUPERSEDE", value)
    assert _start(tmp_path, monkeypatch).early_supersede == mode


@pytest.mark.parametrize("value", ["0", "1"])
def test_both_known_values_of_an_on_by_default_switch_start(value, monkeypatch, tmp_path):
    monkeypatch.setenv(
        "TRTLLM_KV_POOL_KEEP_FLOW", value
    )  # (recipes that set =1, the default: a no-op)
    assert _start(tmp_path, monkeypatch).keep_flow is (value == "1")
