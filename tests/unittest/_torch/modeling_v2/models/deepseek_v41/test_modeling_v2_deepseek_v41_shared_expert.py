# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recover the shared expert from the operands used by prefill and decode."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_fp8 import (
    k64_prefill_supported,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.shared_expert import (
    K32SharedExpert,
    load_shared_expert_fp8,
)

PREFIX = "layers.1.ffn.shared_experts."


def _checkpoint(hidden: int, inter: int) -> dict:
    gen = torch.Generator().manual_seed(10)
    weights = {}
    for name in ("w1", "w3", "w2"):
        n, k = (hidden, inter) if name == "w2" else (inter, hidden)
        data = torch.randn(n, k, generator=gen).to(torch.float8_e4m3fn)
        codes = torch.randint(110, 128, (n // 32, k // 32), generator=gen, dtype=torch.uint8)
        data.view(torch.uint8)[:, :2] = torch.tensor([1, 129], dtype=torch.uint8)
        codes[:, 0], codes[:, 1] = 110, 127
        weights[PREFIX + name + ".weight"] = data
        weights[PREFIX + name + ".scale"] = codes.view(torch.float8_e8m0fnu)
    return weights


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp,hidden,inter", [(1, 256, 768), (8, 256, 768), (8, 128, 256)])
def test_shared_expert_checkpoint_shards(tp, hidden, inter):
    prefix = PREFIX
    weights = _checkpoint(hidden, inter)

    def check(w13, s13, w2, s2, start, width):
        for name, w, s in zip(("w1", "w3", "w2"), (*w13.chunk(2), w2), (*s13.chunk(2), s2)):
            data = weights[prefix + name + ".weight"].view(torch.uint8)
            codes = weights[prefix + name + ".scale"].view(torch.uint8).repeat_interleave(32, 0)
            dim = 1 if name == "w2" else 0
            step = 32 if dim else 1
            assert torch.equal(
                w.view(torch.uint8).narrow(dim, 0, width), data.narrow(dim, start, width)
            )
            assert torch.equal(
                s.narrow(dim, 0, width // step), codes.narrow(dim, start // step, width // step)
            )
            pad = w.shape[dim] - width
            assert (w.view(torch.uint8).narrow(dim, width, pad) == 0).all()
            assert (s.narrow(dim, width // step, pad // step) == 127).all()

    for rank in range(tp):
        expert = K32SharedExpert(hidden, inter, 10.0, tp)
        if tp == 1:
            load_shared_expert_fp8(expert, weights, "layers.1.ffn.", "cpu")
        else:
            expert.load(weights, prefix, "cpu", rank)
        for sf in (expert.sf13, expert.sf2):
            assert sf.stride() == (1, sf.shape[0])
        # The two shards alternate between ranks. Each group of four replicas partitions its shard.
        width = inter if tp == 1 else inter // 2
        base = rank % 2 * width
        check(
            expert.w13,
            expert.sf13.flatten().view(torch.uint8).view(2 * width, -1),
            expert.w2,
            expert.sf2.flatten().view(torch.uint8).view(hidden, -1),
            base,
            width,
        )
        if tp > 1:
            piece = expert.piece
            start = base + rank // 2 * (inter // tp)
            check(*piece, start, inter // tp)
            # Refit must refresh the decode operands at the addresses used by graph replay.
            for name, tensor in weights.items():
                tensor.view(torch.uint8).bitwise_xor_(128 if name.endswith(".weight") else 1)
            expert.load(weights, prefix, "cpu", rank)
            check(*piece, start, inter // tp)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not k64_prefill_supported(0),
    reason="the prefill shared expert's R128c4 codes need SM107 with the Rubin CuTe DSL",
)
def test_refit_refreshes_the_prefill_codes_in_place():
    """Graph replay reads the prefill shared expert's R128c4 codes at their load-time addresses."""
    weights = _checkpoint(256, 768)
    expert = K32SharedExpert(256, 768, 10.0).to("cuda")
    expert.load(weights, PREFIX, "cuda")
    r13, r2 = expert.r13, expert.r2
    before = r13.clone(), r2.clone()
    for name, tensor in weights.items():
        if name.endswith(".scale"):
            tensor.view(torch.uint8).bitwise_xor_(1)
    expert.load(weights, PREFIX, "cuda")
    assert expert.r13 is r13 and expert.r2 is r2
    assert not torch.equal(r13, before[0]) and not torch.equal(r2, before[1])
