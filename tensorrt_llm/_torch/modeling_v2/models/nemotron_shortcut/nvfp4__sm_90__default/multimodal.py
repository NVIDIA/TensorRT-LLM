# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutNvfp4Sm90ForCausalLM, ShortcutNvfp4Sm90Tp4Adp4ForCausalLM


class ShortcutNvfp4Sm90ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs on Hopper (SM90)."""

    llm_class = ShortcutNvfp4Sm90ForCausalLM
    supports_multimodal_breakable_cuda_graph = True


class ShortcutNvfp4Sm90Tp4Adp4ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Serve a multimodal checkpoint with the decoder of `ShortcutNvfp4Sm90Tp4Adp4ForCausalLM`.

    Routing returns this composite only without the encoder tower (`disable_mm_encoder=True`),
    in the deployments that `ShortcutNvfp4Sm90Tp4Adp4ForCausalLM.serves` accepts.
    """

    llm_class = ShortcutNvfp4Sm90Tp4Adp4ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
