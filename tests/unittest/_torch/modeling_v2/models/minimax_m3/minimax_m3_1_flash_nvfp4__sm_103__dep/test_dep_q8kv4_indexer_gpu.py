# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 DEP ModelCore's Q8KV4 decode indexer (`indexer.get_or_plan` / `indexer.run_q8kv4`: the shared plan,
the score kernel and the select) on one sm_103 GPU, against a PyTorch reference over the same quantized index-K.

The index-K pages are quantized by `torch.ops.trtllm.fp4_quantize` (16-element E4M3 scales, unit global scale) and
laid out as `indexer.split_nvfp4_index_k` reads them. The reference dequantizes the page bytes as the kernel does
(E2M1 value times E4M3 block scale, rounded to E4M3) and takes, per (index head, request, logical page before the
query's own page), the highest dot product of the FP8 query with the page's 128 keys, read through the page table.

Two requests, two index heads and one query token each, through a shuffled page table: one request of 41 pages, whose
forced-tail top-16 takes the 15 best scored pages and its own page, and one of 3 pages, which takes all of them. Each
head's best pages differ, and the query's own page and the pages past the sequence hold keys that would outscore every
scored page. Checked: the scores of every scored page, and the selected table.

The kernels are JIT-built on first use; the cache of the first run serves later ones.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        indexer,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

PAGE = indexer.PAGE
HEAD_DIM = indexer.HEAD_DIM
TOPK = indexer.TOPK
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


needs_sm103 = pytest.mark.skipif(not _sm103(), reason="needs an sm_103 GPU")


def _hadamard_row(index: int) -> torch.Tensor:
    """Row `index` of the 128 x 128 Sylvester Hadamard matrix: +-1 entries, rows mutually orthogonal."""
    h = torch.ones(1, 1)
    while h.shape[0] < HEAD_DIM:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h[index].cuda()


def _dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[..., 128, 64] E2M1 bytes (low nibble first) and [..., 128, 8] E4M3 scales -> [..., 128, 128] FP32, each
    value times its block scale rounded to E4M3 as the kernel's dequantization does."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    lut = torch.cat([lut, -lut])
    raw = packed.long()
    values = torch.stack([lut[raw & 0xF], lut[raw >> 4]], -1).flatten(-2)
    block_scale = scales.float().repeat_interleave(16, -1)
    return (values * block_scale).to(torch.float8_e4m3fn).float()


@needs_sm103
def test_q8kv4_indexer_scores_and_selects_against_reference():
    gen = torch.Generator(device="cuda").manual_seed(5)
    heads, max_pages = 2, 48
    lengths = [40 * PAGE + 5, 2 * PAGE + 1]
    batch = len(lengths)
    num_pages = batch * max_pages
    block_table = (
        torch.randperm(num_pages, device="cuda", generator=gen)
        .to(torch.int32)
        .view(batch, max_pages)
    )
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    # The query's own page; the pages before it are scored.
    own_page = [(length - 1) // PAGE for length in lengths]

    # Head h's query is a Hadamard row; a key along another head's row scores 0 for it. Each logical page holds one
    # key along each head's row (tokens 3 and 77): its amplitude, times 128, is the page's score for that head.
    directions = [_hadamard_row(1 + head) for head in range(heads)]
    hot_tokens = (3, 77)
    best = []
    keys = 0.1 * torch.randn(num_pages, PAGE, HEAD_DIM, device="cuda", generator=gen)
    for request in range(batch):
        best.append([])
        for head, direction in enumerate(directions):
            scored = own_page[request]
            amplitude = torch.full((max_pages,), 4.0, device="cuda")
            amplitude[:scored] = 0.1 + 0.3 * torch.rand(scored, device="cuda", generator=gen)
            top = torch.randperm(scored, device="cuda", generator=gen)[: TOPK - 1]
            amplitude[top] = 1.0 + torch.rand(top.numel(), device="cuda", generator=gen)
            best[request].append(sorted(top.tolist()))
            physical = block_table[request].long()
            keys[physical, hot_tokens[head]] = amplitude[:, None] * direction
    q = torch.stack(directions).expand(batch, heads, HEAD_DIM).to(torch.float8_e4m3fn).contiguous()

    data, sf = torch.ops.trtllm.fp4_quantize(
        keys.reshape(-1, HEAD_DIM).to(torch.bfloat16),
        torch.ones(1, dtype=torch.float32, device="cuda"),
        16,
        False,
        False,
    )
    raw = torch.zeros(
        num_pages, 1, PAGE, indexer.NVFP4_INDEX_K_BYTES_PER_TOKEN, dtype=torch.uint8, device="cuda"
    )
    k_data, k_scale = indexer.split_nvfp4_index_k(raw)
    k_data.copy_(data.view(torch.uint8).reshape(num_pages, PAGE, HEAD_DIM // 2))
    k_scale.view(torch.uint8).copy_(sf.view(torch.uint8).reshape(num_pages, PAGE, HEAD_DIM // 16))

    plan = indexer.get_or_plan(
        {}, block_table=block_table, seq_lens=seq_lens, query_len=1, num_heads=heads
    )
    table = indexer.run_q8kv4(plan, q, k_data, k_scale, layer_idx=0)
    torch.cuda.synchronize()
    scores = plan.wrapper._proxy_scores  # [heads, batch * query_len, max_pages]

    dequant = _dequant(k_data, k_scale.float())
    for request in range(batch):
        n = own_page[request] + 1
        pages = dequant[block_table[request, : n - 1].long()]
        for head in range(heads):
            expected = (pages @ q[request, head].float()).amax(-1)
            torch.testing.assert_close(
                scores[head, request, : n - 1], expected, atol=1e-2, rtol=1e-3
            )
            if n <= TOPK:
                selected = list(range(n)) + [-1] * (TOPK - n)
            else:
                ranked = sorted(range(n - 1), key=lambda page: (-float(expected[page]), page))
                assert sorted(ranked[: TOPK - 1]) == best[request][head]
                selected = best[request][head] + [n - 1]
            assert table[request, head].tolist() == selected
