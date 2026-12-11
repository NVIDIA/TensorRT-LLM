# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 DEP target's speculation kernels against the lines they replace, bit for bit, on one GPU."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        fused_lmhead,
        markov_fused,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        tail_kernels as tk,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

DEV = torch.device("cuda")


def _stock_chain(base, first_prev, w1, w2):
    """The stock greedy Markov chain over fp32 base logits: (biased logits, tokens)."""
    B, K, V = base.shape
    prev = first_prev.to(torch.int64)
    out, toks = [], []
    for k in range(K):
        valid = (prev >= 0) & (prev < w1.shape[0])
        emb = torch.where(
            valid[:, None], w1[prev.clamp(0, w1.shape[0] - 1)], torch.zeros_like(w1[:1])
        )
        step = base[:, k] + F.linear(emb, w2)
        prev = torch.argmax(step, -1)
        out.append(step)
        toks.append(prev)
    return torch.stack(out, 1), torch.stack(toks, 1).to(torch.int32)


@pytest.mark.parametrize("rows, vocab", [(8, 5000), (56, 20011)])
def test_argmax_keys_match_torch_argmax(rows, vocab):
    g = torch.Generator(device=DEV).manual_seed(rows)
    x = torch.randn((rows, vocab), generator=g, device=DEV).to(torch.bfloat16)
    x[0, 7] = float("nan")
    x[1, :] = float("-inf")
    assert torch.equal(tk.argmax_rows_bf16(x), torch.argmax(x.float(), -1))


def test_chain_tokens_match_the_stock_chain():
    g = torch.Generator(device=DEV).manual_seed(0)
    B, K, V, R = 4, 7, 6000, 32
    base = torch.randn((B, K, V), generator=g, device=DEV).to(torch.bfloat16)
    w1 = torch.randn((V, R), generator=g, device=DEV).to(torch.bfloat16)
    w2 = torch.randn((V, R), generator=g, device=DEV).to(torch.bfloat16)
    first = torch.tensor([3, -1, 100, V - 1], device=DEV)
    _, ref = _stock_chain(base.float(), first, w1, w2)
    assert torch.equal(tk.chain_tokens(base, first, w1, w2), ref)


def test_fused_markov_chain_matches_the_stock_chain():
    g = torch.Generator(device=DEV).manual_seed(1)
    B, K, V, R = 3, 7, 6000, 32
    base = torch.randn((B, K, V), generator=g, device=DEV)
    w1 = torch.randn((V, R), generator=g, device=DEV).to(torch.bfloat16)
    w2 = torch.randn((V, R), generator=g, device=DEV).to(torch.bfloat16)
    first = torch.tensor([5, 0, V + 3], device=DEV)
    ref, _ = _stock_chain(base, first, w1, w2)
    out = markov_fused.fused_markov_chain_logits(base, first, w1, w2)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))


def test_verify_and_post_match_the_stock_lines():
    g = torch.Generator(device=DEV).manual_seed(2)
    n, K = 5, 7
    target = torch.randint(0, 50, (n * (K + 1),), generator=g, device=DEV)
    draft = target.view(n, K + 1)[:, :K].clone().to(torch.int32)
    draft[1, 2] += 1
    draft[3, 0] += 1
    accepted, nacc, _ = tk.verify_accept(target, draft, n, K, 0)
    t = target.view(n, K + 1)
    match = (draft.to(torch.int64) == t[:, :K]).to(torch.int32).cumprod(1).sum(1) + 1
    assert torch.equal(accepted, t.to(torch.int32)) and torch.equal(nacc, match.to(torch.int32))
    next_draft = torch.randint(0, 50, (n, K), generator=g, device=DEV, dtype=torch.int32)
    bidx = torch.arange(n, device=DEV, dtype=torch.int32)
    out = tk.post_tokens(accepted, nacc, bidx, next_draft, n)
    ref = torch.cat([accepted[bidx.long(), nacc.long() - 1].unsqueeze(1), next_draft], 1)
    assert torch.equal(out, ref)


def test_fused_head_matches_the_stock_head():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("the fused head serves sm_100 / sm_103")
    g = torch.Generator(device=DEV).manual_seed(3)
    head = torch.nn.Linear(256, 4096, bias=False, device=DEV, dtype=torch.bfloat16)
    x = torch.randn((24, 256), generator=g, device=DEV).to(torch.bfloat16)
    first = fused_lmhead.logits(x, head)  # the first call verifies and returns the stock result
    assert first is not None
    out = fused_lmhead.logits(x, head)
    if out is not None:
        assert torch.equal(out.view(torch.int32), head(x).float().view(torch.int32))
