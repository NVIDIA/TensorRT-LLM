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
"""The automatic and explicit modes of the PP context-server knobs (pp_context_server.py)."""

import importlib.util
import pathlib

import pytest

_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "tensorrt_llm/_torch/disaggregation/pp_context_server.py"
)
_spec = importlib.util.spec_from_file_location("pp_context_server_under_test", _PATH)
pcs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pcs)

_PP4 = dict(pp_size=4, disaggregated=True, tp_size=1, cp_size=1, enable_attention_dp=False)


def test_automatic_mode_on_a_disaggregated_pp_server():
    env = pcs.pp_context_server_environ(**_PP4, environ={"TRTLLM_PP_REQ_SEND_ASYNC": "1"})
    assert env["TLLM_PP_STAGE_AGREE"] == "1"
    assert env["TLLM_PP_RING_DEPTH"] == "8"
    assert env["TLLM_PP_P2P_BUFFERED_SLOT_MB"] == "896"
    assert env["TLLM_PP_STAGE_AGREE_SPF_MAX_WAIT_ITERS"] == "512"
    assert env["TRTLLM_PP_CTX_DIAG_GUARD"] == "1"
    assert "TRTLLM_PP_STAGE_KV_BALANCE" not in env
    assert env["TRTLLM_PP_REQ_SEND_ASYNC"] == "1"
    assert pcs.pp_dflash_context_allowed({})


@pytest.mark.parametrize(
    "layout",
    [
        dict(_PP4, pp_size=1),
        dict(_PP4, disaggregated=False),
    ],
)
def test_no_automatic_mode_without_pp_or_disaggregation(layout):
    env = {"X": "1"}
    assert pcs.pp_context_server_environ(**layout, environ=env) is env


def test_layout_outside_the_agreement_keeps_the_layout_free_paths():
    env = pcs.pp_context_server_environ(**dict(_PP4, tp_size=2, pp_size=16), environ={})
    assert env["TLLM_PP_RING_DEPTH"] == "16"
    assert env["TLLM_PP_COMPACT_SPEC_RELAY"] == "1"
    for name in (
        "TLLM_PP_STAGE_AGREE",
        "TLLM_PP_ADOPT_LEADER_SCHEDULE",
        "TLLM_PP_SWA_STAGE_KEEP_QUOTA",
    ):
        assert name not in env


@pytest.mark.parametrize("value", ["0", "1"])
def test_any_knob_selects_the_explicit_mode(value):
    env = {"TLLM_PP_STAGE_AGREE": value}
    assert pcs.pp_context_server_explicit(env)
    assert not pcs.pp_context_server_auto(pp_size=4, disaggregated=True, environ=env)
    assert pcs.pp_context_server_environ(**_PP4, environ=env) is env
    assert not pcs.pp_dflash_context_allowed(env)
    assert pcs.pp_dflash_context_allowed({**env, "TRTLLM_PP_DFLASH_CONTEXT": "1"})


def test_shared_knobs_do_not_select_the_explicit_mode():
    env = {
        "TRTLLM_PP_REQ_SEND_ASYNC": "1",
        "TRTLLM_PP_MULTI_STREAM_SAMPLE": "1",
        "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE": "0",
        "TLLM_PP_STAGE_AGREE": " ",
    }
    assert not pcs.pp_context_server_explicit(env)


@pytest.mark.parametrize("raw, expected", [(None, None), ("", None), ("1", True), ("0", False)])
def test_uneven_fanin_setting(raw, expected):
    env = {} if raw is None else {"TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN": raw}
    assert pcs.pp_uneven_fanin_setting(env) is expected
