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
"""Bad words a reasoning parser declares for its reasoning block."""

from typing import TYPE_CHECKING, Optional

from ..sampling_params import SamplingParams

if TYPE_CHECKING:
    # For annotations only: `llm_args` is heavy and this module is imported by the server.
    from .llm_args import DecodingBaseConfig


def applies_bad_words_on_device(speculative_config: Optional["DecodingBaseConfig"]) -> bool:
    """Whether this deployment applies a request's bad words on the device.

    The one-model speculative sampler does, where the deployment verifies
    through the logits-edit pass (`enable_penalty`): it keeps the last tokens
    of each sequence on the device. Without the pass it rejects a request that
    carries bad words. TorchSampler applies bad words too, but copies a
    request's token history to the host on every step for a bad word of more
    than one token, which grows with the context length.
    """
    spec_dec_mode = getattr(speculative_config, "spec_dec_mode", None)
    if spec_dec_mode is None or not spec_dec_mode.use_one_engine():
        return False
    from .._torch.speculative import spec_sampler_base

    return spec_sampler_base.logit_edits_unsupported_reason(speculative_config) is None


def add_thinking_bad_words(
    sampling_params: SamplingParams,
    *,
    reasoning_parser: Optional[str],
    speculative_config: Optional["DecodingBaseConfig"],
) -> None:
    """Add the reasoning parser's `thinking_bad_words` to the request's bad words.

    Does nothing without a reasoning parser, for a parser that declares none,
    and on a deployment that does not apply bad words on the device
    (`applies_bad_words_on_device`).
    """
    if reasoning_parser is None:
        return
    from .reasoning_parser import ReasoningParserFactory

    words = ReasoningParserFactory.thinking_bad_words(reasoning_parser)
    if not words or not applies_bad_words_on_device(speculative_config):
        return
    bad = sampling_params.bad
    existing = [] if bad is None else [bad] if isinstance(bad, str) else list(bad)
    sampling_params.bad = existing + [word for word in words if word not in existing]
