# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutNvfp4Sm107ForCausalLM


class ShortcutNvfp4Sm107ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs on Rubin (SM107)."""

    llm_class = ShortcutNvfp4Sm107ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
