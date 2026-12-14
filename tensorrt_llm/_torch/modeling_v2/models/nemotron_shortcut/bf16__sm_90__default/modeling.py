# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 text-generation entry point for Hopper (SM90)."""

from __future__ import annotations

from ..decoder import ShortcutSm90ForCausalLM, Sm90ShortcutDecoder
from .weights import load


class ShortcutBf16Sm90ForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = Sm90ShortcutDecoder
    weight_loader = staticmethod(load)
