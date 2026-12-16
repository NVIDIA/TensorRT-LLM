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

from unittest.mock import Mock

import pytest
import torch
from _torch.modeling.test_modeling_multimodal import check_media_admission
from _torch.pyexecutor.multimodal_utils import validate_mm_request
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM
from tensorrt_llm._torch.models.modeling_hyperclovax import HCXVisionForCausalLM
from tensorrt_llm.bindings.executor import RequestType


@pytest.mark.cpu_only
def test_hcx_image_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AutoModelForCausalLM, "from_config", Mock())

    def build_model(disabled: bool) -> HCXVisionForCausalLM:
        config = PretrainedConfig(
            language_config={}, vision_config={"model_type": "clip_vision_model"}
        )
        return HCXVisionForCausalLM(
            ModelConfig(pretrained_config=config, disable_mm_encoder=disabled)
        )

    image = {"image": {"pixel_values": torch.ones(1)}}
    local = build_model(False)
    assert local.mm_encoder is not None
    validate_mm_request(local, image, RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)
    model = build_model(True)
    assert getattr(model, "mm_encoder", None) is None
    check_media_admission(model)
    validate_mm_request(model, image, RequestType.REQUEST_TYPE_GENERATION_ONLY)
    with pytest.raises(ValueError, match="has no local multimodal encoder for image"):
        validate_mm_request(model, image)
