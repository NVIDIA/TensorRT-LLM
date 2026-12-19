# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.handle_additional_outputs import HandleAdditionalOutputs
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, PyResult

pytestmark = pytest.mark.cpu_only


def _request(
    additional_outputs: list[str] | None,
    *,
    context_chunk_size: int = 0,
    state: LlmRequestState = LlmRequestState.GENERATION_IN_PROGRESS,
) -> LlmRequest:
    return cast(
        LlmRequest,
        Mock(
            spec=LlmRequest,
            py_additional_outputs=additional_outputs,
            context_chunk_size=context_chunk_size,
            is_last_context_chunk=context_chunk_size > 0,
            prepopulated_prompt_len=0,
            state=state,
            py_result=PyResult(
                prompt_len=context_chunk_size,
                max_new_tokens=1,
                additional_outputs=additional_outputs,
            ),
        ),
    )


@pytest.mark.parametrize("gather_context", [True, False])
def test_mixed_context_batch(gather_context: bool) -> None:
    req_without_outputs = _request(None, context_chunk_size=2)
    req_with_outputs = _request(["hidden_states"], context_chunk_size=3)
    num_rows = 5 if gather_context else 2
    hidden_states = torch.arange(num_rows * 2).reshape(num_rows, 2)

    HandleAdditionalOutputs()(
        [req_without_outputs, req_with_outputs],
        [],
        {"hidden_states": hidden_states},
        beam_width=2,
        num_context_tokens=5,
    )

    assert req_without_outputs.py_result.additional_context_outputs is None
    assert req_without_outputs.py_result.additional_generation_outputs is None
    expected_context = {"hidden_states": hidden_states[2:5]} if gather_context else {}
    torch.testing.assert_close(
        req_with_outputs.py_result.additional_context_outputs, expected_context
    )
    last_row = hidden_states[4] if gather_context else hidden_states[1]
    torch.testing.assert_close(
        req_with_outputs.py_result.additional_generation_outputs,
        {"hidden_states": torch.stack((last_row, last_row)).unsqueeze(0)},
    )


@pytest.mark.parametrize("beam_width", [1, 2])
def test_mixed_generation_batch(beam_width: int) -> None:
    req_without_outputs = _request(None)
    req_with_outputs = _request(["hidden_states"])
    req_completed = _request(["hidden_states"], state=LlmRequestState.GENERATION_COMPLETE)
    num_rows = 3 * beam_width
    hidden_states = torch.arange(num_rows * 2).reshape(num_rows, 2)

    HandleAdditionalOutputs()(
        [],
        [req_without_outputs, req_with_outputs, req_completed],
        {"hidden_states": hidden_states},
        beam_width=beam_width,
        num_context_tokens=0,
    )

    assert req_without_outputs.py_result.additional_generation_outputs is None
    torch.testing.assert_close(
        req_with_outputs.py_result.additional_generation_outputs,
        {"hidden_states": hidden_states[beam_width : 2 * beam_width].unsqueeze(0)},
    )
    assert req_completed.py_result.additional_generation_outputs == {}


@pytest.mark.parametrize("gather_context", [True, False])
@pytest.mark.parametrize("context_requests_output", [True, False], ids=["context", "generation"])
def test_mixed_context_and_generation_batch(
    gather_context: bool, context_requests_output: bool
) -> None:
    outputs = ["hidden_states"]
    context_req = _request(outputs if context_requests_output else None, context_chunk_size=3)
    generation_req = _request(None if context_requests_output else outputs)
    num_rows = 4 if gather_context else 2
    hidden_states = torch.arange(num_rows * 2).reshape(num_rows, 2)

    HandleAdditionalOutputs()(
        [context_req],
        [generation_req],
        {"hidden_states": hidden_states},
        beam_width=1,
        num_context_tokens=3,
    )

    if context_requests_output:
        expected_context = {"hidden_states": hidden_states[:3]} if gather_context else {}
        torch.testing.assert_close(
            context_req.py_result.additional_context_outputs, expected_context
        )
        last_row = hidden_states[2:3] if gather_context else hidden_states[:1]
        torch.testing.assert_close(
            context_req.py_result.additional_generation_outputs,
            {"hidden_states": last_row.unsqueeze(0)},
        )
        assert generation_req.py_result.additional_generation_outputs is None
    else:
        assert context_req.py_result.additional_context_outputs is None
        assert context_req.py_result.additional_generation_outputs is None
        torch.testing.assert_close(
            generation_req.py_result.additional_generation_outputs,
            {"hidden_states": hidden_states[-1:].unsqueeze(0)},
        )
