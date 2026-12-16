# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 text-generation entry point for sm_10x (sm_100 2x4; sm_103; sm_107 with at least 256 GiB)."""

from ..decoder import ShortcutDecoder, ShortcutForCausalLM
from .weights import load


class ShortcutBf16ForCausalLM(ShortcutForCausalLM):
    decoder_cls = ShortcutDecoder
    weight_loader = staticmethod(load)
