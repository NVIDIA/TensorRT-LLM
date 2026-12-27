# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill context scorer of `msa_ctx/scorer.py` selects the same blocks as the indexer's select.

For random E4M3 index-Q and index-K over single- and multi-request prefill steps:

* the Q8KV8 page maxima equal an FP32 PyTorch reference on every cell the select reads;
* the top-k table equals the select contract on those maxima bit for bit, for every chunk count the plan can pick;
* the step's plan takes the top-k path exactly on the tile-select shapes;
* a layer with BF16 index-Q gets None from the hooked select before any scorer plan is built.
"""

import importlib.util

import numpy as np
import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the dep4ctx prefill scorer runs on sm_103", allow_module_level=True)
if importlib.util.find_spec("fmha_sm100_q8kv8") is None:
    pytest.skip(
        "the packaged Q8KV8 scorer (fmha_sm100_q8kv8) is not installed", allow_module_level=True
    )

from types import SimpleNamespace  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.msa_ctx import (  # noqa: E402, E501
    backend,
    scorer,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.msa_ctx import (  # noqa: E402, E501
    scorer_kernels as kernels,
)

HEADS = 4
DIM = 128
PAGE = 128
TOPK = 16
INVALID_HI = 0x7F800000


def _reference_select(scores: torch.Tensor, n_valid: torch.Tensor) -> torch.Tensor:
    """The select contract on [heads, pages, tokens] maxima: [tokens, heads, 16] int32."""
    _, pages, _ = scores.shape
    s = scores.permute(2, 0, 1).contiguous()  # [tokens, heads, pages]
    page = torch.arange(pages, device=s.device)
    last = (n_valid.to(torch.int64) - 1)[:, None, None]
    s = torch.where(page < last, s, torch.tensor(float("-inf"), device=s.device))
    s = torch.where(page == last, torch.tensor(1.0e29, device=s.device), s)
    bits = s.view(torch.int32).to(torch.int64)
    hi = torch.where(bits < 0, bits & 0x7FFFFFFF, -1 - bits)
    order = (hi * (1 << 32) + page).argsort(dim=-1)[..., :TOPK]
    picked = torch.where(hi.gather(-1, order) < INVALID_HI, order, pages)
    picked = picked.sort(dim=-1).values
    picked = torch.where(picked == pages, -1, picked)
    out = torch.full((*picked.shape[:2], TOPK), -1, dtype=torch.int32, device=s.device)
    out[..., : picked.shape[-1]] = picked.to(torch.int32)
    return out


def _torch_maxima(q, k, qo_lens, kv_lens, max_pages):
    """FP32 Q.K page maxima [heads, pages, tokens] of each request's rows over its own pages (NaN elsewhere)."""
    out = torch.full((HEADS, max_pages, q.shape[0]), float("nan"), device=q.device)
    row = page0 = 0
    for qo, kv in zip(qo_lens, kv_lens):
        pages = -(-kv // PAGE)
        keys = k[page0 : page0 + pages, 0].float().reshape(pages * PAGE, DIM)
        dots = torch.einsum("thd,kd->htk", q[row : row + qo].float(), keys)
        dots[..., kv:] = float("-inf")
        out[:, :pages, row : row + qo] = dots.view(HEADS, qo, pages, PAGE).amax(-1).transpose(1, 2)
        row += qo
        page0 += pages
    return out


def _step(qo_lens, kv_lens, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = sum(qo_lens)
    pages_total = sum(-(-kv // PAGE) for kv in kv_lens)
    q = (torch.randn((tokens, HEADS, DIM), device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    k = (torch.randn((pages_total, 1, PAGE, DIM), device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    n_valid = torch.cat(
        [
            (kv - qo + torch.arange(qo, device="cuda")) // PAGE + 1
            for qo, kv in zip(qo_lens, kv_lens)
        ]
    ).to(torch.int32)
    return q, k, n_valid


CASES = [
    ((300, 128, 77), (300, 5000, 2077)),
    ((256, 256), (20_000, 70_000)),
]
CASE_IDS = ["short", "long"]


@pytest.mark.parametrize("qo_lens, kv_lens", CASES, ids=CASE_IDS)
def test_scorer_selects_the_reference_blocks(qo_lens, kv_lens):
    device = torch.device("cuda", torch.cuda.current_device())
    q, k, n_valid = _step(qo_lens, kv_lens, seed=len(qo_lens) + sum(kv_lens))
    host, total_q, max_pages, pages_total = scorer.host_inputs(
        np.asarray(qo_lens, dtype=np.int64), np.asarray(kv_lens, dtype=np.int64)
    )
    batch = len(qo_lens)
    staged = torch.from_numpy(host).to(device)
    cu_q, seq_lens = staged[: batch + 1], staged[batch + 1 : 2 * batch + 1]
    table = staged[2 * batch + 1 :].view(batch, max_pages)
    plan = scorer._StepPlan(
        None, total_q, HEADS, max_pages, pages_total, (cu_q, seq_lens, table, max(qo_lens))
    )
    plan.plan = scorer._plan_state(
        cu_q,
        seq_lens,
        table,
        total_q=total_q,
        max_seqlen_q=max(qo_lens),
        max_pages=max_pages,
        num_heads=HEADS,
    )
    maxima = scorer._head_major(plan, q, k)

    # The head-major maxima on the cells the select reads.
    expected = _torch_maxima(q, k, qo_lens, kv_lens, max_pages)
    read = torch.arange(max_pages, device=device)[None, :, None] < (n_valid - 1)[None, None, :]
    read = read.expand_as(maxima)
    torch.testing.assert_close(maxima[read], expected[read], rtol=1e-5, atol=1e-4)

    reference = _reference_select(maxima, n_valid)
    for chunks in kernels.CHUNK_CHOICES:
        plan.topk_chunks = chunks
        plan.topk_chunk = kernels.chunk_pages(max_pages, chunks)
        plan.topk = scorer._plan_state(
            cu_q,
            seq_lens,
            table,
            total_q=total_q,
            max_seqlen_q=max(qo_lens),
            max_pages=max_pages,
            num_heads=HEADS,
            topk_chunk=plan.topk_chunk,
        )
        assert torch.equal(scorer._topk(plan, q, k, n_valid), reference), f"{chunks} chunk(s)"

    qo_cpu = torch.tensor(qo_lens, dtype=torch.int32)
    kv_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    step = scorer._new_plan(qo_cpu, kv_cpu, HEADS, device)
    wants_topk = total_q >= 256 and 129 <= max_pages <= scorer.MAX_PAGES
    assert (step.topk is not None) == wants_topk
    if wants_topk:
        assert torch.equal(scorer._topk(step, q, k, n_valid), reference)


def test_a_bf16_index_q_layer_gets_no_scorer_plan():
    qo_lens, kv_lens = (300,), (40_000,)
    q, k, n_valid = _step(qo_lens, kv_lens, seed=7)
    config = SimpleNamespace(
        num_kv_heads=HEADS, num_index_heads=HEADS, topk=TOPK, init_blocks=0, local_blocks=1
    )
    indexer = backend.Dep4ctxMsaIndexer(config)
    qo_cpu = torch.tensor(qo_lens, dtype=torch.int32)
    kv_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    offset_cpu = kv_cpu - qo_cpu
    kv_indices = torch.arange(int(k.shape[0]), dtype=torch.int32, device="cuda")
    scorer._STEP.update(key=None, plan=None)
    table = indexer.select_prefill_hooked(
        q.to(torch.bfloat16), k, qo_cpu, kv_cpu, offset_cpu, kv_indices, n_valid
    )
    assert table is None
    assert scorer._STEP == {"key": None, "plan": None}
