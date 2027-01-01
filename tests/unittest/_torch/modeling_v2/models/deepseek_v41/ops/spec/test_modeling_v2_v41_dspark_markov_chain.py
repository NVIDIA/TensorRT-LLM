# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the DeepSeek-V4.1 v41_dspark_markov_chain: the DSpark draft's whole Markov block on a replicated head in
one persistent SM107 launch."""

import pytest
import torch
import torch.nn.functional as F

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec.dspark_markov_chain import (  # noqa: E402
    v41_dspark_markov_chain as op,
)

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("v41_dspark_markov_chain requires SM107 and the CuTe DSL", allow_module_level=True)

from tensorrt_llm._torch.attention.kernels.blackwell.dspark import tp_argmax  # noqa: E402

R = 256


def _inputs(spec, seed):
    b, k, v = spec["batch"], spec["block"], spec["vocab"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    w1 = (torch.randn(v, R, generator=g, device="cuda") * 0.05).bfloat16().contiguous()
    w2 = (torch.randn(v, R, generator=g, device="cuda") * 0.05).bfloat16().contiguous()
    base = torch.randn(b, k, v, generator=g, device="cuda") * 2.0
    if spec.get("ties"):
        base = (base * 4).round() / 4
        w1 = ((w1.float() * 64).round() / 64).bfloat16().contiguous()
        w2 = ((w2.float() * 64).round() / 64).bfloat16().contiguous()
    base = base.bfloat16().contiguous()
    if spec.get("nan"):
        idx = torch.randint(0, base.numel(), (b * k * 3,), generator=g, device="cuda")
        base.view(-1)[idx] = float("nan")
    bonus = torch.randint(0, v, (b,), generator=g, device="cuda", dtype=torch.int64)
    if spec.get("bonus_oob"):
        bonus = torch.where(
            torch.arange(b, device="cuda") % 7 == 3, torch.full_like(bonus, v + 5), bonus
        )
    return base, w1, w2, bonus


def _loop(base, w1, w2, bonus):
    b, k, v = base.shape
    parts = -(-v // tp_argmax.WORDS_PER_PART)
    latent = torch.empty((b, R), device=base.device, dtype=torch.bfloat16)
    tp_argmax.masked_embedding(bonus.long(), w1, latent)
    out = []
    for step in range(k):
        packet = torch.empty((b, parts, 2), device=base.device, dtype=torch.float32)
        tp_argmax.local_candidates(base[:, step], F.linear(latent, w2), 0, v, packet)
        prev = torch.empty((b,), device=base.device, dtype=torch.int64)
        last = step + 1 == k
        tp_argmax.global_argmax(
            packet,
            prev,
            v,
            embedding_weight=None if last else w1,
            embedding_output=None if last else latent,
        )
        out.append(prev)
    return torch.stack(out, 1)


def _assert_reference_ids(base, w2, w1, bonus, toks):
    """``reference``'s ids, except at a near tie: where a row first differs, the reference's logits at the two ids lie
    within one BF16 ulp of each id's bias (two FP32 summation orders can round a bias either way)."""
    ref = op.reference(base, w2, w1, bonus)
    differs = toks != ref
    vocab = base.shape[-1]
    for row in differs.any(1).nonzero().flatten().tolist():
        step = int(differs[row].nonzero()[0])
        prev = int(bonus[row] if step == 0 else ref[row, step - 1])
        latent = w1[prev].float() if 0 <= prev < vocab else torch.zeros(R, device=base.device)
        with true_fp32_matmul():
            bias = (latent @ w2.float().t()).to(torch.bfloat16).float()
        logits = base[row, step].float() + bias
        want, got = int(ref[row, step]), int(toks[row, step])
        band = torch.finfo(torch.bfloat16).eps * (bias[want].abs() + bias[got].abs())
        assert logits[want] - logits[got] <= band, (row, step, want, got)


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_cells_tokens_equal_loop(cell, certifying):  # noqa: F811
    """The loop's ids, and ``reference``'s up to near ties."""
    certifying(op)
    base, w1, w2, bonus = _inputs(cell.spec, cell.seed_base())
    assert op.takes(base, w2, w1, bonus)
    op.is_valid(base, w2, w1, bonus)
    toks = op(base, w2, w1, bonus)
    ref = _loop(base, w1, w2, bonus)
    torch.cuda.synchronize()
    assert toks.dtype == torch.int64 and toks.shape == ref.shape
    assert torch.equal(toks, ref)
    _assert_reference_ids(base, w2, w1, bonus, toks)


def test_rows_that_left_the_batch_never_match_a_wrapped_tag():
    """64 rows, then 32, then 64 again under the first launch's tag (as after the epoch wraps): the rows the 32-row
    launch left hold no tag, so the third launch waits for its own entries and equals the loop."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels import (
        dspark_markov_persist_sm107 as persist,
    )

    spec = dict(op.CELLS[0].spec, batch=64)
    k = spec["block"]
    ws = persist.workspace(torch.device("cuda"), k)
    torch.cuda.synchronize()
    start = int(ws[0])
    base, w1, w2, bonus = _inputs(spec, 1)
    op(base, w2, w1, bonus)
    base, w1, w2, bonus = _inputs(dict(spec, batch=32), 2)
    op(base, w2, w1, bonus)
    torch.cuda.synchronize()
    units = (ws.numel() - 16 - k * 128) // (k * 128)
    entries = ws[16 : 16 + k * 128 * units].view(k, 128, units)
    winners = ws[16 + k * 128 * units :].view(k, 128)
    assert not entries[:, 32:64].any() and not winners[:, 32:64].any()
    ws[0] = start
    base, w1, w2, bonus = _inputs(spec, 3)
    toks = op(base, w2, w1, bonus)
    ref = _loop(base, w1, w2, bonus)
    torch.cuda.synchronize()
    assert torch.equal(toks, ref)
