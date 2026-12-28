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


import pytest
from _torch.modeling.test_modeling_multimodal import (
    check_multimodal_constructor_admission,
    tiny_text_config,
)
from transformers import LlavaNextConfig


@pytest.mark.cpu_only
def test_multimodal_constructor_admission() -> None:
    config = LlavaNextConfig(
        text_config=dict(
            **tiny_text_config(), model_type="llama", architectures=["LlamaForCausalLM"]
        ),
        vision_config=dict(
            model_type="clip_vision_model",
            hidden_size=16,
            num_hidden_layers=0,
            num_attention_heads=1,
            image_size=4,
            patch_size=2,
        ),
    )
    check_multimodal_constructor_admission("LlavaNextForConditionalGeneration", config)
