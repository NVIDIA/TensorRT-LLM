# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutMxfp8ForCausalLM


class ShortcutMxfp8ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs."""

    llm_class = ShortcutMxfp8ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
