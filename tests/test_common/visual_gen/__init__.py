# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from unittest import mock

import torch


def record_token_tags(tags: list[list[int]]) -> mock._patch:
    """Patch VANILLA to record the token tags of each call."""
    from tensorrt_llm._torch.visual_gen.attention.backends.vanilla import VanillaAttention

    forward = VanillaAttention.forward

    def record(
        self: VanillaAttention,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        token_tags = kwargs["token_tags"]
        assert isinstance(token_tags, torch.Tensor)
        tags.append(token_tags.tolist())
        return forward(self, q, k, v, **kwargs)

    return mock.patch.object(VanillaAttention, "forward", record)
