# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutBf16ForCausalLM


class ShortcutBf16ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs."""

    llm_class = ShortcutBf16ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
