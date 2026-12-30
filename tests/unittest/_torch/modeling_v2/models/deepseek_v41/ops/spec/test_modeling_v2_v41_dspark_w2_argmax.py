# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the DeepSeek-V4.1 v41_dspark_w2_argmax: one DSpark Markov position (the W2 bias GEMM, the base add and
the per-part local argmax) in one SM107 launch."""

import pytest
import torch
import torch.nn.functional as F

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec.dspark_w2_argmax import (  # noqa: E402
    MIN_ROWS,
    v41_dspark_w2_argmax,
)

op = v41_dspark_w2_argmax

if (
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not op.available()
):
    pytest.skip("v41_dspark_w2_argmax requires SM107 and the CuTe DSL", allow_module_level=True)

from tensorrt_llm._torch.attention.kernels.blackwell.dspark import tp_argmax  # noqa: E402

V, R = 129280, 256
BF16_ULP = 2.0**-8


def _inputs(batch, block, seed, ties=False, vocab=V):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w1 = (torch.randn(vocab, R, generator=g, device="cuda") * 0.05).bfloat16().contiguous()
    w2 = (torch.randn(vocab, R, generator=g, device="cuda") * 0.05).bfloat16().contiguous()
    base = torch.randn(batch, block, vocab, generator=g, device="cuda") * 2.0
    if ties:
        # A coarse grid on both addends: many equal sums per row, so the lowest id has to win.
        base = (base * 4).round() / 4
        w1 = ((w1.float() * 64).round() / 64).bfloat16()
        w2 = ((w2.float() * 64).round() / 64).bfloat16()
    base = base.bfloat16().contiguous()
    bonus = torch.randint(0, vocab, (batch,), generator=g, device="cuda", dtype=torch.int64)
    return base, w1, w2, bonus


def _chain(base, w1, w2, bonus, block, fused):
    """CompactTPArgmax's replicated Markov loop: the op (fused) or F.linear + local_candidates per position."""
    batch, vocab = base.shape[0], w2.shape[0]
    parts = op.parts(batch, base.device) if fused else -(-vocab // tp_argmax.WORDS_PER_PART)
    previous = bonus.long()
    latent = torch.empty((batch, R), device=base.device, dtype=torch.bfloat16)
    tp_argmax.masked_embedding(previous, w1, latent)
    out = []
    for step in range(block):
        packet = torch.empty((batch, parts, 2), device=base.device, dtype=torch.float32)
        if fused:
            op(latent, w2, base[:, step], 0, vocab, packet)
        else:
            tp_argmax.local_candidates(base[:, step], F.linear(latent, w2), 0, vocab, packet)
        previous = torch.empty((batch,), device=base.device, dtype=torch.int64)
        last = step + 1 == block
        tp_argmax.global_argmax(
            packet,
            previous,
            vocab,
            embedding_weight=None if last else w1,
            embedding_output=None if last else latent,
        )
        out.append(previous)
    return torch.stack(out, 1)


def _cell_args(spec, seed):
    batch, vocab = spec["batch"], spec["vocab"]
    offset, global_vocab = spec.get("offset", 0), spec.get("global_vocab", vocab)
    base, _, w2, _ = _inputs(batch, 1, seed, spec.get("ties", False), vocab)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    latent = torch.randn(batch, R, generator=g, device="cuda") * 0.05
    if spec.get("ties", False):
        latent = (latent * 64).round() / 64  # on w2's grid too: equal biases, so equal sums
    latent = latent.bfloat16()
    packet = torch.empty(
        (batch, op.parts(batch, latent.device), 2), device="cuda", dtype=torch.float32
    )
    return latent, w2, base[:, 0], offset, global_vocab, packet


def _check_band(latent, w2, base_step, offset, got, ref):
    """Values within one BF16 ulp of the bias's scale; an id may differ only where the reference's own values at the
    two ids are within that band (a near-tie the two FP32 summation orders can round either way)."""
    with true_fp32_matmul():
        bias = (latent.float() @ w2.float().t()).to(torch.bfloat16).float()
    band = BF16_ULP * bias.abs().amax(dim=1).clamp_min(
        2.0**-24
    )  # one ulp of the largest bias of the row
    dv = (got[..., 0] - ref[..., 0]).abs()
    assert bool((dv <= band[:, None]).all()), (
        f"max value diff {dv.max().item()} > band {band.max().item()}"
    )
    gi, ri = got[..., 1].long(), ref[..., 1].long()
    rows, parts = torch.nonzero(gi != ri, as_tuple=True)
    if rows.numel():
        logits = base_step.float() + bias
        at_got = logits[rows, gi[rows, parts] - offset]
        at_ref = logits[rows, ri[rows, parts] - offset]
        assert bool(((at_ref - at_got).abs() <= band[rows]).all()), (
            f"{rows.numel()} ids differ beyond a near-tie"
        )
    return rows.numel()


CELL_SPECS = [c.spec for c in op.CELLS] + [
    dict(batch=1, vocab=V),
    dict(batch=8, vocab=V),
    dict(batch=32, vocab=V),
    dict(batch=127, vocab=V),
    dict(batch=129, vocab=V),
    dict(batch=256, vocab=V),
]


@pytest.mark.parametrize(
    "spec", CELL_SPECS, ids=lambda s: "-".join(f"{k}{v}" for k, v in s.items())
)
def test_packets_within_the_bf16_band_of_the_reference(spec, certifying) -> None:  # noqa: F811
    certifying(op)
    for trial in range(2):
        latent, w2, base_step, offset, global_vocab, packet = _cell_args(
            spec, 1000 * trial + spec["batch"]
        )
        got = op(latent, w2, base_step, offset, global_vocab, packet)
        ref = op.reference(latent, w2, base_step, offset, global_vocab, packet)
        torch.cuda.synchronize()
        _check_band(latent, w2, base_step, offset, got, ref)


@pytest.mark.parametrize("block", [2, 3, 5])
@pytest.mark.parametrize(
    "batch", [1, 8, 16, 17, 32, 42, 63, 64, 90, 127, 128, 129, 176, 192, 256, 271, 680]
)
def test_chain_proposes_the_loops_token_ids(batch, block) -> None:
    for ties in (False, True):
        base, w1, w2, bonus = _inputs(batch, block, 7 * batch + 31 * block + int(ties), ties)
        with validating(op):
            got = _chain(base, w1, w2, bonus, block, fused=True)
        ref = _chain(base, w1, w2, bonus, block, fused=False)
        torch.cuda.synchronize()
        assert torch.equal(got, ref), (
            f"ties={ties}: {(got != ref).sum().item()} of {ref.numel()} ids differ"
        )


def test_is_valid_refuses_what_the_kernel_would_answer_wrongly() -> None:
    latent, w2, base_step, offset, global_vocab, packet = _cell_args(
        dict(batch=MIN_ROWS, vocab=V), 3
    )
    op.is_valid(latent, w2, base_step, offset, global_vocab, packet)
    with pytest.raises(AssertionError):
        op.is_valid(latent, w2, base_step, offset, global_vocab, packet.half())
    with pytest.raises(AssertionError):
        op.is_valid(latent, w2, base_step, offset, global_vocab, packet[:-1])
    with pytest.raises(AssertionError):
        op.is_valid(latent, w2, base_step, 8, global_vocab, packet)  # ids past the vocabulary
    with pytest.raises(AssertionError):
        op.is_valid(latent[:, :128].contiguous(), w2, base_step, offset, global_vocab, packet)
