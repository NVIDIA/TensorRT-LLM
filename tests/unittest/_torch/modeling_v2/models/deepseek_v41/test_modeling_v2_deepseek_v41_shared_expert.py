# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recover the shared expert from the operands used by prefill and decode."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.loaders import load_o_a
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_fp8 import (
    k64_prefill_supported,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.shared_expert import (
    K32SharedExpert,
    SharedExpertFp8,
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


def _block128(weights: dict, stem: str, rows: slice = slice(None)):
    """Plain-torch reference of a block-128 load: the E4M3 values times 2^(code - 127), rounded to bf16, then E4M3
    over power-of-two 128x128 tile multipliers (the tile's amax / 448 rounded up to a power of two)."""
    q = weights[stem + ".weight"]
    codes = weights[stem + ".scale"].view(torch.uint8)
    scale = torch.exp2(codes.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    dense = (q.float() * scale).to(torch.bfloat16)[rows].float()
    r, c = dense.shape
    ratio = dense.reshape(r // 128, 128, c // 128, 128).abs().amax(dim=(1, 3)) / 448.0
    tile = torch.where(ratio > 0, torch.exp2(torch.ceil(torch.log2(ratio))), torch.ones_like(ratio))
    expanded = tile.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return (dense / expanded).to(torch.float8_e4m3fn), tile


@pytest.mark.cpu_only
@pytest.mark.parametrize("encoding", ["uint8", "float8_e8m0fnu", "float32"])
def test_block128_loads_read_every_scale_encoding(encoding):
    """SM103's block-128 loads (the separate shared expert and the grouped O-A rows) read the checkpoint's UE8M0 block
    scales as 2^(code - 127), whether they come as raw bytes, `float8_e8m0fnu` or FP32 multipliers."""
    hidden, inter = 256, 256
    weights = _checkpoint(hidden, inter)
    o_a = PREFIX.replace("ffn.shared_experts.", "attn.wo_a")
    weights[o_a + ".weight"] = weights[PREFIX + "w2.weight"]
    weights[o_a + ".scale"] = weights[PREFIX + "w2.scale"]
    reference = dict(weights)
    for key, value in weights.items():
        if key.endswith(".scale"):
            codes = value.view(torch.uint8)
            weights[key] = {
                "uint8": codes,
                "float8_e8m0fnu": value,
                "float32": torch.exp2(codes.float() - 127),
            }[encoding]

    expert = SharedExpertFp8(hidden, inter, 10.0)
    load_shared_expert_fp8(expert, weights, "layers.1.ffn.", "cpu")
    w1, s1 = _block128(reference, PREFIX + "w1")
    w3, s3 = _block128(reference, PREFIX + "w3")
    w2, s2 = _block128(reference, PREFIX + "w2")
    assert torch.equal(expert.w13.view(torch.uint8), torch.cat([w1, w3]).view(torch.uint8))
    assert torch.equal(expert.s13, torch.cat([s1, s3]))
    assert torch.equal(expert.w2.view(torch.uint8), w2.view(torch.uint8))
    assert torch.equal(expert.s2, s2)

    weight = torch.empty(128, hidden, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, hidden // 128, dtype=torch.float32)
    load_o_a(weight, scale, weights, o_a + ".weight", "cpu", (128, 256))
    want_w, want_s = _block128(reference, o_a, slice(128, 256))
    assert torch.equal(weight.view(torch.uint8), want_w.view(torch.uint8))
    assert torch.equal(scale, want_s)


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
