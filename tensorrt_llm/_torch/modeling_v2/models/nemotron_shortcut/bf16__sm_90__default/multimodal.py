# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..multimodal import ShortcutMultimodalModel
from .modeling import ShortcutBf16Sm90ForCausalLM, ShortcutBf16Sm90Tp8ForCausalLM


class ShortcutBf16Sm90ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Generate text conditioned on visual inputs on Hopper (SM90)."""

    llm_class = ShortcutBf16Sm90ForCausalLM
    supports_multimodal_breakable_cuda_graph = True


class ShortcutBf16Sm90Tp8ForConditionalGenerationV2(ShortcutMultimodalModel):
    """Serve a multimodal checkpoint with the decoder of `ShortcutBf16Sm90Tp8ForCausalLM`.

    Routing returns this composite only without the encoder tower (`disable_mm_encoder=True`),
    in the deployments that `ShortcutBf16Sm90Tp8ForCausalLM.serves` accepts.
    """

    llm_class = ShortcutBf16Sm90Tp8ForCausalLM
    supports_multimodal_breakable_cuda_graph = True
