# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutNvfp4Sm90ForCausalLM


class ShortcutNvfp4Sm90ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs on Hopper (SM90)."""

    llm_class = ShortcutNvfp4Sm90ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
