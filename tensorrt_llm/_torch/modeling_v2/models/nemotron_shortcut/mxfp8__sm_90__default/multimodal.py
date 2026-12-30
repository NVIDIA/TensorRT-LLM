# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutMxfp8Sm90ForCausalLM, ShortcutMxfp8Sm90Tp4ForCausalLM


class ShortcutMxfp8Sm90ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs on Hopper (SM90)."""

    llm_class = ShortcutMxfp8Sm90ForCausalLM
    supports_multimodal_breakable_cuda_graph = True


class ShortcutMxfp8Sm90Tp4ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Serve a multimodal checkpoint with the decoder of `ShortcutMxfp8Sm90Tp4ForCausalLM`.

    Routing returns this composite only without the encoder tower (`disable_mm_encoder=True`),
    in the deployments that `ShortcutMxfp8Sm90Tp4ForCausalLM.serves` accepts.
    """

    llm_class = ShortcutMxfp8Sm90Tp4ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
