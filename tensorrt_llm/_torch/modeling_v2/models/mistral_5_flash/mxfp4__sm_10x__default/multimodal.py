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
"""SM10x MXFP4-expert multimodal conditional generation target for Mistral 5 Flash."""

from __future__ import annotations

from typing import Any, Literal

from ..multimodal import Mistral5FlashMultimodalModel
from .modeling import Mistral5FlashMxfp4ForCausalLM
from .weights import load_mistral_5_flash_checkpoint


class Mistral5FlashMxfp4ForConditionalGenerationV2(Mistral5FlashMultimodalModel):
    """Phase-1 SM100/SM103/SM107 VLM composite combining Pixtral vision and MXFP4 decoder."""

    llm_class = Mistral5FlashMxfp4ForCausalLM

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """Delegate preferred cache transceiver runtime to the text LLM target."""
        return cls.llm_class.get_preferred_transceiver_runtime(pretrained_config)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        load_mistral_5_flash_checkpoint(self, checkpoint_dir)
        self.llm.post_load_weights()
