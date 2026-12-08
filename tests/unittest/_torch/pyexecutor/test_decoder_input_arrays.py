# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packing context tokens as int32 arrays matches the per-token list packing."""

import numpy as np
import torch

import tensorrt_llm
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    _pack_token_views,
    _pinned_int32,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm.llmapi import SamplingParams


def _request(tokens: list[int], request_id: int) -> LlmRequest:
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            SamplingParams()._get_sampling_config()
        ),
        is_streaming=False,
    )


def test_array_packing_matches_list_packing() -> None:
    rng = np.random.default_rng(0)
    input_ids, position_ids, views, starts = [], [], [], []
    for request_id in range(6):
        length = int(rng.integers(1, 300))
        request = _request(rng.integers(0, 2**31 - 1, size=length).tolist(), request_id)
        begin = int(rng.integers(0, length))
        # A chunk may end past the prompt (the first one does); both reads stop at its end.
        end = length + 8 if request_id == 0 else begin + int(rng.integers(0, length - begin + 8))
        tokens = request.get_tokens_range(0, begin, end)
        input_ids.extend(tokens)
        position_ids.extend(range(begin, begin + len(tokens)))
        views.append(request.get_tokens_view(0)[begin:end])
        starts.append(begin)

    tokens, positions = _pack_token_views(views, starts)

    assert tokens.dtype == np.int32 and positions.dtype == np.int32
    assert tokens.tolist() == input_ids
    assert positions.tolist() == position_ids
    assert torch.equal(_pinned_int32(tokens, []), torch.tensor(input_ids, dtype=torch.int))
    tail = [7, 8, 9]
    packed = _pinned_int32(positions + 5, tail)
    assert packed.dtype == torch.int32
    assert packed.tolist() == [position + 5 for position in position_ids] + tail
