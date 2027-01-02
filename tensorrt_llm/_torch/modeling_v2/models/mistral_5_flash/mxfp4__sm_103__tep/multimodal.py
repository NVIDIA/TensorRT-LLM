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
"""Dedicated GB300 / SM103 attention-TP multimodal target for Mistral 5 Flash."""

from __future__ import annotations

from typing import Any, Literal

from ..multimodal import Mistral5FlashMultimodalModel
from ..sm103_common.layer_views import _Sm103RuntimeHooksDescriptor
from .modeling import Mistral5FlashMxfp4Sm103TepForCausalLM
from .weights import load_checkpoint as _load_tep_checkpoint


class Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2(Mistral5FlashMultimodalModel):
    """Dedicated SM103 TEP VLM composite combining Pixtral vision and SM103 TEP decoder."""

    llm_class = Mistral5FlashMxfp4Sm103TepForCausalLM
    supports_periodic_conversation_snapshots = True
    # Expose SM103 RuntimeHooks directly on the outer routed VLM class (runtime_hooks.py:15-16:
    # engine reads runtime_hooks_of(model_engine.model) on the routed outer class, which is
    # ConditionalGenerationV2 for multimodal ML5 checkpoints!).
    runtime_hooks = _Sm103RuntimeHooksDescriptor()

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Delegate TEP vocab-shard sampling flag to the inner language model."""
        return bool(getattr(self.language_model, "samples_from_vocab_shards", False))

    @property
    def spec_samples_sharded_temperature(self) -> bool:
        """Delegate TEP sharded temperature-only sampling flag to the inner language model."""
        return bool(getattr(self.language_model, "spec_samples_sharded_temperature", False))

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """Delegate preferred cache transceiver runtime to the text LLM target."""
        return cls.llm_class.get_preferred_transceiver_runtime(pretrained_config)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        _load_tep_checkpoint(self, checkpoint_dir)
