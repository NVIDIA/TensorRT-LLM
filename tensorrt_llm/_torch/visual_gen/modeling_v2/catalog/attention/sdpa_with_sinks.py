# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from ._key_padding import AttentionOpWrapper


class SdpaWithSinks(AttentionOpWrapper):
    """Noncausal PyTorch SDPA over [B,S,H,D] with one learned sink logit per head.

    A sink is an extra key that every query scores ``attention_sinks[h]`` and whose value is zero.
    Only a zero key gives a score that does not depend on the query, so the sink is a zero K/V row
    whose column gets ``attention_sinks[h]`` as an additive bias.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (Cell("Distinct sinks around the typical log-sum-exp", dict(rows=257, heads=6)),)

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_sinks: torch.Tensor,
        *,
        scale: float,
    ) -> torch.Tensor:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        k, v = (F.pad(x, (0, 0, 0, 1)) for x in (k, v))
        bias = F.pad(attention_sinks.to(q.dtype).view(1, -1, 1, 1), (k.shape[2] - 1, 0))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=scale)
        return out.transpose(1, 2)

    def reference(self, q, k, v, attention_sinks, *, scale):
        scores = torch.einsum("bqhd,bkhd->bhqk", q.double(), k.double()) * scale
        sink = attention_sinks.double().view(1, -1, 1, 1).expand(*scores.shape[:3], 1)
        weights = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        return torch.einsum("bhqk,bkhd->bqhd", weights, v.double()).to(q.dtype)

    def is_valid(self, q, k, v, attention_sinks, *, scale):
        assert q.ndim == 4 and k.shape == v.shape and q.shape[2:] == k.shape[2:]
        assert attention_sinks.shape == (q.shape[2],)


sdpa_with_sinks = SdpaWithSinks()
