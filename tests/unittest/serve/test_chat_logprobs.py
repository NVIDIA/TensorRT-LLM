# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chat logprobs report the sampled token separately from the top candidates."""

from types import SimpleNamespace

import pytest

from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
from tensorrt_llm.serve.postprocess_handlers import ChatPostprocArgs, create_logprobs

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "sampled,k,expected",
    [
        ("C", 2, [("A", -0.5), ("B", -2.0)]),
        ("B", 2, [("A", -0.5), ("B", -2.0)]),
        ("C", 1, [("A", -0.5)]),
        ("C", 0, []),
    ],
)
def test_chat_top_logprobs(sampled: str, k: int, expected: list[tuple[str, float]]) -> None:
    request = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], logprobs=True, top_logprobs=k
    )
    args = ChatPostprocArgs.from_request(request)
    # The sampler inserts the selected token first, including when it ties the cutoff.
    scores = {"A": Logprob(-0.5, rank=1), "B": Logprob(-2.0, rank=2), "C": Logprob(-2.0, rank=3)}
    entries = {ord(token): scores[token] for token in (sampled, "A", "B")}
    result = create_logprobs(
        [ord(sampled)], SimpleNamespace(decode=chr), [entries], args.top_logprobs
    )
    (chosen,) = result.content
    assert (chosen.token, chosen.logprob) == (sampled, -2.0)
    assert [(item.token, item.logprob) for item in chosen.top_logprobs or []] == expected


def test_chat_top_logprobs_without_ranks() -> None:
    entries = {2: Logprob(-3.0), 1: Logprob(-1.0)}
    result = create_logprobs([2], SimpleNamespace(decode=str), [entries], top_logprobs=1)
    (candidate,) = result.content[0].top_logprobs
    assert (candidate.token, candidate.logprob) == ("1", -1.0)
