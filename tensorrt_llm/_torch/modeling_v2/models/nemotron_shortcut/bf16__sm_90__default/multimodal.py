# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutBf16Sm90ForCausalLM


class ShortcutBf16Sm90ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs on Hopper (SM90)."""

    llm_class = ShortcutBf16Sm90ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
