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
"""The EAGLE-3 draft layer's sliding window is set by
``Eagle3DecodingConfig.draft_sliding_window`` and is off otherwise."""

from types import SimpleNamespace

import pydantic
import pytest

from tensorrt_llm._torch.models.modeling_speculative import _draft_attention_window
from tensorrt_llm.llmapi.llm_args import (
    DecodingBaseConfig,
    Eagle3DecodingConfig,
    EagleDecodingConfig,
)

pytestmark = pytest.mark.cpu_only


def _model_config(spec_config):
    return SimpleNamespace(spec_config=spec_config)


@pytest.mark.parametrize("window", [1, 512, 2048])
def test_window_comes_from_spec_config(window):
    spec_config = SimpleNamespace(draft_sliding_window=window)
    assert _draft_attention_window(_model_config(spec_config)) == window


def test_window_is_off_when_unset():
    spec_config = SimpleNamespace(draft_sliding_window=None)
    assert _draft_attention_window(_model_config(spec_config)) is None


@pytest.mark.parametrize(
    "spec_config",
    [
        None,
        # A speculative config without the field, such as another decoding mode.
        SimpleNamespace(),
    ],
)
def test_window_is_off_without_the_field(spec_config):
    assert _draft_attention_window(_model_config(spec_config)) is None


def test_checkpoint_window_does_not_enable_the_flag():
    # Only the config field turns the window on, not a draft checkpoint's own
    # sliding_window settings.
    spec_config = SimpleNamespace(draft_sliding_window=None)
    model_config = SimpleNamespace(
        spec_config=spec_config,
        pretrained_config=SimpleNamespace(sliding_window=2048, use_sliding_window=True),
    )
    assert _draft_attention_window(model_config) is None


def test_field_defaults_to_none_and_accepts_a_window(tmp_path):
    base = Eagle3DecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
    assert base.draft_sliding_window is None
    config = Eagle3DecodingConfig(
        max_draft_len=3, speculative_model=str(tmp_path), draft_sliding_window=2048
    )
    assert config.draft_sliding_window == 2048


@pytest.mark.parametrize("window", [0, -1])
def test_field_rejects_non_positive_windows(tmp_path, window):
    with pytest.raises(pydantic.ValidationError, match="draft_sliding_window"):
        Eagle3DecodingConfig(
            max_draft_len=3, speculative_model=str(tmp_path), draft_sliding_window=window
        )


def test_field_exists_only_on_eagle3():
    assert "draft_sliding_window" in Eagle3DecodingConfig.model_fields
    assert "draft_sliding_window" not in EagleDecodingConfig.model_fields
    assert "draft_sliding_window" not in DecodingBaseConfig.model_fields
