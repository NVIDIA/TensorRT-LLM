# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which requests for target logprobs are refused at admission."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.speculative.spec_sampler_base import (
    UNSUPPORTED_LOGPROBS_GUIDED_MSG,
    _is_sampled_temperature_only,
    one_model_sampling_rejection_reason,
    target_logprobs_unsupported_reason,
)
from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams


@pytest.mark.cpu_only
def test_confidence_scheduling_refuses_logprobs_at_admission():
    """DSpark confidence scheduling verifies ragged windows, which are not scored."""
    assert (
        target_logprobs_unsupported_reason(SimpleNamespace(enable_confidence_scheduling=False))
        is None
    )
    reason = target_logprobs_unsupported_reason(SimpleNamespace(enable_confidence_scheduling=True))
    assert reason is not None and "confidence scheduling" in reason


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(temperature=0.8), True),
        # Unset fields resolve to the greedy defaults or to no filter, as the executor reads them.
        (dict(), False),
        (dict(top_p=1.0), True),
        (dict(temperature=0.8, top_p=1.0), True),
        (dict(temperature=0.8, top_k=2**31 - 1), True),
        (dict(temperature=0.8, top_p=0.9), False),
        (dict(temperature=0.8, top_k=5), False),
        (dict(temperature=0.8, min_p=0.1), False),
        (dict(temperature=0.0), False),
    ],
)
def test_sampled_temperature_only(kwargs, expected):
    assert _is_sampled_temperature_only(SamplingParams(**kwargs)) is expected


@pytest.mark.cpu_only
def test_guided_decoding_refuses_logprobs_at_admission():
    """The grammar mask edits the target logits in place before they are scored."""
    guided = GuidedDecodingParams(json_object=True)
    with_logprobs = SamplingParams(logprobs=0, logprobs_simple_format=True, guided_decoding=guided)
    assert one_model_sampling_rejection_reason(with_logprobs) == UNSUPPORTED_LOGPROBS_GUIDED_MSG
    assert one_model_sampling_rejection_reason(SamplingParams(guided_decoding=guided)) is None
