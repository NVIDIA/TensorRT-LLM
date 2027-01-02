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
"""SM10x MXFP4-expert CausalLM target for Mistral 5 Flash."""

from __future__ import annotations

from typing import Any, Literal

from ..decoder import Mistral5FlashDecoder, Mistral5FlashForCausalLM
from .weights import load_mistral_5_flash_checkpoint, load_mistral_5_flash_weights


class Mistral5FlashMxfp4ForCausalLM(Mistral5FlashForCausalLM):
    """Phase-1 SM100/SM103/SM107 CausalLM target with MXFP4 routed experts."""

    decoder_cls = Mistral5FlashDecoder
    weight_loader = staticmethod(load_mistral_5_flash_weights)
    moe_impls_honored: frozenset[str] = frozenset()
    draft_moe_impls_honored: frozenset[str] = frozenset()

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """Require the Python NIXL transceiver for hybrid KV + GDP disaggregated serving."""
        del pretrained_config
        return "PYTHON"

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        load_mistral_5_flash_checkpoint(self, checkpoint_dir)
        self.post_load_weights()
