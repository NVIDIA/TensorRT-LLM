# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_FUSED_VERIFY on an SM107 GPU at the DEP verify shapes with 7 draft tokens (vocab 200064): ``fused_verify``
returns the stock accept's tokens and counts bit for bit (SOFTMAX_MC -> TOPP_DET -> the padding requests' uniform probs
-> REJ_MC_FI's slot-indexed chain sampling), and the op's oracle output is the stock renormalized target probabilities
bit for bit, at 10 / 8 / 1 requests, BF16 and FP32 logits, peaked, flat, tied, masked and wide-nucleus rows, mixed
temperatures (incl. 0) and top_p (incl. 1), padding requests, BF16 rows with few distinct values, eager and replayed
from a CUDA graph on new inputs; a changed seed changes the tokens at 8+ requests (negative control). Skips on a build
without the op."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    fused_verify,
    pad_fill,
    rej_mc_fi,
    softmax_mc,
    topp_det,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops


def _ready() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
        and fused_verify.fused_verify_op() is not None
        and softmax_mc.mc_op() is not None
        and topp_det.topp_det_op() is not None
        and rej_mc_fi.mc_fi_slots_op() is not None
    )


pytestmark = pytest.mark.skipif(
    not _ready(), reason="needs an SM107 GPU and a build with the fused verify op"
)

K, V, SLOTS = 7, 200064, 24
DUMMY = SLOTS - 1


def _case(batch, seed, dtype=torch.bfloat16, mixed=False, pad=()):
    rows = batch * (K + 1)
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, V, generator=g, device="cuda") * 2.0
    for r in range(rows):
        kind = r % 6
        if kind in (0, 1, 2):  # peaked
            ids = torch.randint(0, V, (24,), generator=g, device="cuda")
            x[r, ids] += 16.0 - 1.2 * torch.arange(24, device="cuda", dtype=torch.float32)
        elif kind == 3:  # flat: the nucleus spans most of the vocabulary
            x[r] *= 0.15
        elif kind == 4:  # ~3000 tokens near 3e-4: the threshold bucket in [2^-15, 2^-12)
            x[r] = x[r] * 0.5 - 12.0
            ids = torch.randperm(V, generator=g, device="cuda")[:3000]
            x[r, ids] = torch.randn(3000, generator=g, device="cuda") * 0.3
        else:  # ties at the threshold and masked columns
            ids = torch.randperm(V, generator=g, device="cuda")[:64]
            x[r] -= 6.0
            x[r, ids] = 4.0
            x[r, torch.randperm(V, generator=g, device="cuda")[:5000]] = float("-inf")
    if mixed:
        temps = torch.tensor([0.6, 1.0, 1.4, 1.0, 0.0, 2.0, 1.0, 0.9], device="cuda").repeat(batch)
        top_p = torch.tensor([0.95, 0.5, 1.0, 0.999, 0.3, 0.9, 0.95, 0.8], device="cuda").repeat(
            batch
        )
        x[temps == 0] = torch.nan_to_num(x[temps == 0], neginf=-1.0e4)
    else:
        temps = torch.ones(rows, device="cuda")
        top_p = torch.full((rows,), 0.95, device="cuda")
    logits = x.to(dtype).contiguous()
    slot_ids = torch.randperm(SLOTS - 1, generator=g, device="cuda")[:batch].to(torch.int64)
    for b in pad:
        slot_ids[b] = DUMMY
    buf = torch.zeros(SLOTS, K, V, device="cuda")
    tokens = torch.empty(batch, K, dtype=torch.int32, device="cuda")
    xf = torch.nan_to_num(logits.float(), neginf=-1.0e30)
    for b in range(batch):
        for i in range(K):
            q = torch.softmax(
                xf[b * (K + 1) + i] + torch.randn(V, generator=g, device="cuda"), dim=-1
            )
            buf[slot_ids[b], i] = q
            tokens[b, i] = (
                torch.multinomial(q, 1, generator=g)[0]
                if (b + i) % 2
                else torch.argmax(xf[b * (K + 1) + i])
            )
    seed = torch.randint(0, 2**62, (batch,), generator=g, device="cuda")
    offset = torch.randint(0, 2**40, (batch,), generator=g, device="cuda")
    return dict(
        logits=logits,
        temps=temps,
        top_p=top_p,
        slot_ids=slot_ids,
        buf=buf,
        tokens=tokens,
        seed=seed,
        offset=offset,
        padding_slot=DUMMY if pad else -1,
    )


def _stock(c):
    batch = c["tokens"].shape[0]
    rows = batch * (K + 1)
    pad_rows = (c["slot_ids"] == c["padding_slot"]).repeat_interleave(K + 1)
    probs = softmax_mc.softmax_mc(c["logits"], c["temps"])
    probs = topp_det.top_p_renorm_det(probs, c["top_p"])
    if c["padding_slot"] >= 0:
        assert pad_fill.pad_rows_fill(probs, pad_rows, 1.0 / V, None) is not None
    out = rej_mc_fi.chain_spec_mc_fi_slots(
        c["buf"], c["slot_ids"], K, c["tokens"], probs.view(batch, K + 1, V), c["seed"], c["offset"]
    )
    assert probs.shape[0] == rows and out is not None
    return probs, out


def _fused(c):
    return fused_verify.fused_verify(
        c["logits"],
        c["temps"],
        c["top_p"],
        c["tokens"],
        c["buf"],
        c["slot_ids"],
        c["padding_slot"],
        c["seed"],
        c["offset"],
    )


def _oracle(c):
    rows = c["logits"].shape[0]
    probs = torch.full((rows, V), float("nan"), device="cuda")
    family_ops().minimax_m31_fused_verify(
        c["logits"],
        c["temps"],
        c["top_p"],
        c["tokens"],
        c["buf"],
        c["slot_ids"],
        c["padding_slot"],
        1.0 / V,
        c["seed"],
        c["offset"],
        fused_verify.prebuild(),
        2,
        16,
        probs,
    )
    return probs


@pytest.mark.parametrize(
    "batch,dtype,mixed,pad",
    [
        (10, torch.bfloat16, False, ()),
        (8, torch.bfloat16, False, ()),
        (10, torch.float32, False, ()),
        (1, torch.bfloat16, True, ()),
        (10, torch.bfloat16, True, (3, 9)),
        (8, torch.float32, True, (0,)),
    ],
)
def test_bitwise_the_stock_accept(batch, dtype, mixed, pad):
    c = _case(batch, 17 + batch, dtype, mixed, pad)
    probs, (st, sn) = _stock(c)
    ft, fn = _fused(c)
    assert torch.equal(st, ft) and torch.equal(sn, fn)
    assert torch.equal(probs.view(torch.int32), _oracle(c).view(torch.int32))
    if batch >= 8:
        # negative control: another Philox seed gives other tokens
        c["seed"] = c["seed"] + 1
        _, (st2, sn2) = _stock(c)
        assert not (torch.equal(st, st2) and torch.equal(sn, sn2))


def test_bitwise_repeated_logit_values():
    # BF16 rows with few distinct values: one value per row (a 16-bit pattern counter wraps), and rows rounded to
    # whole numbers (thousands of repeats per value), alongside the usual rows.
    c = _case(10, 41)
    x = c["logits"].float()
    x[1::8] = 0.0
    x[2::8] = torch.round(x[2::8] * 4.0)
    x[5::8] = torch.round(x[5::8])
    c["logits"] = x.to(torch.bfloat16).contiguous()
    probs, (st, sn) = _stock(c)
    ft, fn = _fused(c)
    assert torch.equal(st, ft) and torch.equal(sn, fn)
    assert torch.equal(probs.view(torch.int32), _oracle(c).view(torch.int32))


def test_graph_replay_on_new_inputs():
    c = _case(10, 5)
    _fused(c)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _fused(c)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ft, fn = _fused(c)
    c2 = _case(10, 6)
    for key in ("logits", "temps", "top_p", "slot_ids", "buf", "tokens", "seed", "offset"):
        c[key].copy_(c2[key])
    g.replay()
    torch.cuda.synchronize()
    _, (st, sn) = _stock(c2)
    assert torch.equal(st, ft) and torch.equal(sn, fn)
