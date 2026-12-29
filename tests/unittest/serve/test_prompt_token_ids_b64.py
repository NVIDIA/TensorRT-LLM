# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context server's base64 relay of the prompt (``prompt_token_ids_b64``)."""

import base64
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_server import _encode_prompt_token_ids_b64

pytestmark = pytest.mark.cpu_only


def _count_conversions(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Record each np.asarray call: the relay's conversion of a list of Python ints."""
    conversions = []
    asarray = np.asarray
    monkeypatch.setattr(
        np, "asarray", lambda *args, **kwargs: conversions.append(args) or asarray(*args, **kwargs)
    )
    return conversions


def test_context_relay_reuses_the_bytes_its_worker_got(monkeypatch: pytest.MonkeyPatch) -> None:
    """A relayed context response's base64 comes from the bytes its worker got.

    A context-only request built with keep_prompt_int32 encodes its prompt once. Its pickle sends
    those bytes to the worker, and the relay sends the same bytes, with no second conversion.
    """
    ids = list(range(1, 65))
    req = GenerationRequest(
        prompt_token_ids=ids,
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
    )
    _, sent = req.__getstate__()["_prompt_token_ids"]  # submitting pickles it once
    result = GenerationResult(req)
    expected = base64.b64encode(np.array(ids, dtype=np.int32).tobytes()).decode("ascii")
    conversions = _count_conversions(monkeypatch)
    assert _encode_prompt_token_ids_b64(result, result.prompt_token_ids) == expected
    assert req._prompt_int32_bytes() is sent
    assert conversions == []  # the relay sends the kept bytes as they are
    # Without a request to reuse, the relay converts the response's own ids once.
    assert _encode_prompt_token_ids_b64(SimpleNamespace(), ids) == expected
    assert len(conversions) == 1


def test_context_relay_converts_the_response_ids_when_the_kept_bytes_do_not_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The relay sends a request's kept bytes only when they hold the response's number of ids.

    The request kept the bytes of a 3-id prompt, and the response's prompt has 2 ids. The relay
    converts the response's ids, once, and sends them instead.
    """
    req = GenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
    )
    result = GenerationResult(req)
    conversions = _count_conversions(monkeypatch)
    encoded = _encode_prompt_token_ids_b64(result, [8, 9])
    assert np.frombuffer(base64.b64decode(encoded), dtype=np.int32).tolist() == [8, 9]
    assert len(conversions) == 1
