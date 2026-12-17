# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_LOGITS_BF16_DRAFT on CPU tensors and stub heads.

The draft head override returns None (the stock logits processor) unless the BF16 draft path takes the call, which it
does only when the ancestral block sampler is the installed override. CPU only.
"""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_logits,
)
from tensorrt_llm._torch.modules import logits_processor as lp
from tensorrt_llm._torch.speculative import dspark

pytestmark = pytest.mark.cpu_only


class _Head(torch.nn.Module):
    def __init__(self, n=256, k=128, dtype=torch.bfloat16):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n, k, dtype=dtype), requires_grad=False)
        self.bias = None

    def forward(self, x):
        return F.linear(x, self.weight)


def test_draft_head_bf16_to_block_sampler(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        gumbel_draft,
    )

    monkeypatch.setattr(dspark, "_ANCESTRAL_BLOCK_OVERRIDE", gumbel_draft.draw_block)
    monkeypatch.setattr(gumbel_draft, "block_sampler", lambda: object())

    class Draft:
        lm_head = _Head()

    class Worker:
        guided_decoder = None

    hidden = torch.randn(14, 128, dtype=torch.bfloat16)
    out = draft_logits.draft_head(Worker(), Draft(), hidden)
    assert out.dtype == torch.bfloat16 and out.is_contiguous()
    assert torch.equal(out, Draft.lm_head(hidden))
    # A guided decoder keeps the stock processor (FP32).
    Worker.guided_decoder = object()
    assert draft_logits.draft_head(Worker(), Draft(), hidden) is None


def _presence_penalty_(logits: torch.Tensor, token: int, penalty: float) -> torch.Tensor:
    """An in-place presence penalty on one token, as the sampler applies penalties to its logits."""
    logits[:, token] -= penalty
    return logits


def test_bf16_draft_logits_widen_exactly_so_penalties_and_acceptance_see_the_stock_values(
    monkeypatch,
):
    """DEP_LOGITS_BF16_DRAFT hands the BF16 head output to the block sampler, which widens each value on load; the
    stock processor widens the same BF16 output with ``.float()``. BF16 -> FP32 is exact, so every consumer (the Markov
    bias add, the softmax that stores q, and any penalty a stock path would apply to its FP32 copy) reads identical
    values, and the target's verify logits are another processor's output. Rejection sampling therefore sees the same
    q and p and commits the same tokens."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        gumbel_draft,
    )

    monkeypatch.setattr(dspark, "_ANCESTRAL_BLOCK_OVERRIDE", gumbel_draft.draw_block)
    monkeypatch.setattr(gumbel_draft, "block_sampler", lambda: object())

    class Draft:
        lm_head = _Head()

    class Worker:
        guided_decoder = None

    hidden = torch.randn(14, 128, dtype=torch.bfloat16)
    bf16 = draft_logits.draft_head(Worker(), Draft(), hidden)
    stock = lp.LogitsProcessor()(hidden, Draft.lm_head, None, True)
    assert bf16.dtype == torch.bfloat16 and stock.dtype == torch.float32
    widened = bf16.float()
    assert torch.equal(widened, stock)
    # Penalties on the widened copy equal penalties on the stock copy, so the draws and q match.
    token = int(stock[0].argmax())
    a = _presence_penalty_(widened.clone(), token, 0.005)
    b = _presence_penalty_(stock.clone(), token, 0.005)
    assert torch.equal(a, b) and torch.equal(a.argmax(-1), b.argmax(-1))
    assert torch.equal(torch.softmax(a, -1), torch.softmax(b, -1))


def test_dep_installs_its_spec_hooks_on_its_own_worker(monkeypatch):
    """The DEP model's draft head, fused verify and early position-0 hooks go on its own spec worker: the worker of a
    model loaded later keeps the stock paths."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        modeling as dep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import gumbel_draft as family_gumbel

    monkeypatch.setattr(family_gumbel, "block_sampler", lambda: object())
    monkeypatch.setattr(dep_modeling._fv, "fused_verify_op", lambda: object())
    worker = object.__new__(dspark.DSparkWorker)
    dep_modeling._install_spec_worker_overrides(worker)
    assert worker.draft_head_override is draft_logits.draft_head
    assert worker.fused_verify_override is dep_modeling._fv.fused_verify
    assert worker.predraft_hook == (
        family_gumbel.prestart_block,
        family_gumbel.markov_sampling.join_early,
    )
    later = object.__new__(dspark.DSparkWorker)
    assert later.draft_head_override is None
    assert later.fused_verify_override is None
    assert later.predraft_hook is None
