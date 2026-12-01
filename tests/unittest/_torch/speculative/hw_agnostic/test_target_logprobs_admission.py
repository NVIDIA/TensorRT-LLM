# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which requests for target logprobs are refused at admission."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.speculative.spec_sampler_base import (
    _is_sampled_temperature_only,
    target_logprobs_unsupported_reason,
)
from tensorrt_llm.sampling_params import SamplingParams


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
