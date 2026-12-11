# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generation-only int32 prompt path (TRTLLM_DISAGG_GEN_TOKEN_ARRAY, default off)."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import llm_request as lr
from tensorrt_llm.bindings import executor as tllm_executor

GEN_ONLY = tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY
CTX_ONLY = tllm_executor.RequestType.REQUEST_TYPE_CONTEXT_ONLY


def _fake(request_type):
    return SimpleNamespace(
        request_type=request_type, input_token_ids=[1, 2, 3], input_token_ids_np="ARRAY"
    )


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(lr, "_GEN_TOKEN_ARRAY", None)
    yield
    lr._GEN_TOKEN_ARRAY = None


def test_default_off_uses_list(monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", raising=False)
    assert lr._gen_only_input_tokens(_fake(GEN_ONLY)) == [1, 2, 3]


@pytest.mark.parametrize("has_accessor", [True, False])
def test_enabled_generation_only(monkeypatch, has_accessor):
    monkeypatch.setenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", "1")
    if has_accessor:
        monkeypatch.setattr(
            lr.ExecutorRequest, "input_token_ids_np", property(lambda self: None), raising=False
        )
    elif hasattr(lr.ExecutorRequest, "input_token_ids_np"):
        pytest.skip("binding has the accessor")
    want = "ARRAY" if has_accessor else [1, 2, 3]
    assert lr._gen_only_input_tokens(_fake(GEN_ONLY)) == want


def test_enabled_other_types_use_list(monkeypatch):
    monkeypatch.setenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", "1")
    monkeypatch.setattr(
        lr.ExecutorRequest, "input_token_ids_np", property(lambda self: None), raising=False
    )
    assert lr._gen_only_input_tokens(_fake(CTX_ONLY)) == [1, 2, 3]


@pytest.mark.skipif(
    not hasattr(lr.ExecutorRequest, "input_token_ids_np"), reason="needs the rebuilt binding"
)
def test_binding_array_matches_list():
    """Rebuilt image only: the accessor returns an owned int32 copy, and LlmRequest built from it holds the same
    tokens as from the list."""
    import numpy as np

    toks = list(range(5, 4101))
    req = tllm_executor.Request(input_token_ids=toks, max_tokens=4)
    arr = req.input_token_ids_np
    assert arr.dtype == np.int32 and arr.tolist() == toks
    arr[0] = -1  # owned copy: the request is unchanged
    assert req.input_token_ids[0] == 5
    sc = tllm_executor.SamplingConfig()
    a = lr.LlmRequest(
        request_id=1,
        max_new_tokens=4,
        input_tokens=req.input_token_ids_np,
        sampling_config=sc,
        is_streaming=False,
    )
    b = lr.LlmRequest(
        request_id=2, max_new_tokens=4, input_tokens=toks, sampling_config=sc, is_streaming=False
    )
    assert a.get_tokens(0) == b.get_tokens(0) == toks
