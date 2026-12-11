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
"""A Muse Spark checkpoint refuses VANILLA attention, target or DFlash drafter.

The check runs on the rank once the drafter's AUTO is resolved, so an AUTO
that lands on VANILLA is refused too, with the reason TRTLLM was unavailable.
Other checkpoints keep every backend. An opt-in environment variable admits the
VANILLA drafter, with a warning, but never VANILLA target attention.
"""

import json
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor_creator
from tensorrt_llm._torch.pyexecutor.py_executor_creator import (
    ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR,
    _reject_musespark_vanilla_attention,
)
from tensorrt_llm._torch.speculative import dflash_attention
from tensorrt_llm.llmapi import DFlashDecodingConfig

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _escape_unset(monkeypatch):
    monkeypatch.delenv(ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR, raising=False)


@pytest.fixture
def warnings(monkeypatch):
    seen = []
    monkeypatch.setattr(
        py_executor_creator.logger,
        "warning_once",
        lambda message, **kwargs: seen.append((message, kwargs)),
    )
    return seen


@pytest.fixture(params=["muse_spark", "musespark_open_omni"])
def muse_dir(request, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": request.param}))
    return str(tmp_path)


@pytest.fixture
def other_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    return str(tmp_path)


def _dflash(backend):
    return DFlashDecodingConfig(max_draft_len=7, attention_backend=backend)


def test_muse_refuses_an_explicit_vanilla_drafter(muse_dir):
    with pytest.raises(ValueError, match="VANILLA DFlash drafter"):
        _reject_musespark_vanilla_attention("TRTLLM", _dflash("VANILLA"), muse_dir, "VANILLA")


def test_muse_refuses_an_auto_drafter_that_resolved_to_vanilla(muse_dir, monkeypatch):
    monkeypatch.setattr(
        dflash_attention, "dflash_trtllm_gen_unavailability_reason", lambda: "requires SM100"
    )
    with pytest.raises(ValueError, match=r"AUTO resolved to VANILLA \(TRTLLM is unavailable"):
        _reject_musespark_vanilla_attention("TRTLLM", _dflash("VANILLA"), muse_dir, "AUTO")


def test_muse_refuses_vanilla_target_attention(muse_dir):
    with pytest.raises(ValueError, match="VANILLA target attention"):
        _reject_musespark_vanilla_attention("VANILLA", None, muse_dir, None)
    with pytest.raises(ValueError, match="VANILLA target attention"):
        _reject_musespark_vanilla_attention("VANILLA", _dflash("TRTLLM"), muse_dir, "TRTLLM")


@pytest.mark.parametrize("backend", ["TRTLLM", "FA4"])
def test_muse_keeps_paged_drafters_and_trtllm_target(muse_dir, backend):
    _reject_musespark_vanilla_attention("TRTLLM", _dflash(backend), muse_dir, backend)
    _reject_musespark_vanilla_attention("TRTLLM", None, muse_dir, None)


def test_muse_leaves_other_speculation_alone(muse_dir):
    other = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dflash=lambda: False), attention_backend="VANILLA"
    )
    _reject_musespark_vanilla_attention("TRTLLM", other, muse_dir, "VANILLA")


def test_other_checkpoints_keep_vanilla(other_dir, tmp_path):
    _reject_musespark_vanilla_attention("VANILLA", _dflash("VANILLA"), other_dir, "VANILLA")
    _reject_musespark_vanilla_attention("VANILLA", _dflash("VANILLA"), None, "VANILLA")
    missing = tmp_path / "no_config"
    missing.mkdir()
    _reject_musespark_vanilla_attention("VANILLA", _dflash("VANILLA"), str(missing), "VANILLA")


def test_escape_set_to_anything_but_one_still_refuses(muse_dir, monkeypatch, warnings):
    for value in ("0", "", "true"):
        monkeypatch.setenv(ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR, value)
        with pytest.raises(ValueError, match="VANILLA DFlash drafter"):
            _reject_musespark_vanilla_attention("TRTLLM", _dflash("VANILLA"), muse_dir, "VANILLA")
    assert warnings == []


@pytest.mark.parametrize("requested", ["VANILLA", "AUTO"])
def test_escape_admits_a_vanilla_drafter_with_one_warning(
    muse_dir, monkeypatch, warnings, requested
):
    monkeypatch.setenv(ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR, "1")
    monkeypatch.setattr(
        dflash_attention, "dflash_trtllm_gen_unavailability_reason", lambda: "requires SM100"
    )
    _reject_musespark_vanilla_attention("TRTLLM", _dflash("VANILLA"), muse_dir, requested)
    assert len(warnings) == 1
    message, kwargs = warnings[0]
    assert kwargs.get("key") == "musespark_vanilla_dflash_drafter"
    assert ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR in message
    assert "private arena" in message
    assert "prefix-cache hits" in message
    assert "disaggregated context transfers" in message


def test_escape_keeps_refusing_vanilla_target_attention(muse_dir, monkeypatch, warnings):
    monkeypatch.setenv(ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR, "1")
    with pytest.raises(ValueError, match="VANILLA target attention"):
        _reject_musespark_vanilla_attention("VANILLA", _dflash("VANILLA"), muse_dir, "VANILLA")
    with pytest.raises(ValueError, match="VANILLA target attention"):
        _reject_musespark_vanilla_attention("VANILLA", None, muse_dir, None)
    assert warnings == []


def test_escape_is_silent_for_paged_drafters(muse_dir, monkeypatch, warnings):
    monkeypatch.setenv(ALLOW_MUSESPARK_VANILLA_DFLASH_DRAFTER_ENV_VAR, "1")
    _reject_musespark_vanilla_attention("TRTLLM", _dflash("TRTLLM"), muse_dir, "TRTLLM")
    _reject_musespark_vanilla_attention("TRTLLM", None, muse_dir, None)
    assert warnings == []
