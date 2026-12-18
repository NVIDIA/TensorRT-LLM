# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_FP8_CTX_ZERO_V_TAIL: the V rows past each context request's KV length in its last page are zeroed, nothing
else.

The trtllm-gen paged context (and decode) kernel loads whole pages and multiplies masked zero probabilities into those
rows, so one stale e4m3 NaN byte there turns every row of the request into NaN (GB300: V tail
only; K tails and pages the request does not own are harmless).
"""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import _zero_context_v_tails

PAGE, HEADS, DIM = 32, 4, 16


def _pool_and_tables(lens, device):
    blocks_per_req = [-(-n // PAGE) for n in lens]
    total = 2 * sum(blocks_per_req) + 3  # K and V sub-blocks per block, plus blocks no request owns
    pool = torch.randint(0, 256, (total, HEADS, PAGE, DIM), dtype=torch.uint8, device=device)
    pool[pool == 0] = 1  # no accidental zeros, so every zero below was written by the function
    tables = torch.zeros(len(lens), 2, max(blocks_per_req), dtype=torch.int32, device=device)
    nxt = 0
    for r, nb in enumerate(blocks_per_req):
        for b in range(nb):
            tables[r, 0, b], tables[r, 1, b] = nxt, nxt + 1
            nxt += 2
    return pool.view(torch.float8_e4m3fn), tables


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("lens", [[6], [157158 % 4096 + 1], [32], [64, 1], [33, 31, 96, 7]])
def test_only_the_v_tail_of_the_last_page_is_zeroed(device, lens):
    pool, tables = _pool_and_tables(lens, device)
    before = pool.view(torch.uint8).clone()
    kv_lens = torch.tensor(lens, dtype=torch.int32, device=device)
    _zero_context_v_tails(pool, tables, kv_lens, len(lens), PAGE)
    after = pool.view(torch.uint8)
    expected = before.clone()
    for r, n in enumerate(lens):
        rem = n % PAGE
        if rem:
            v_page = int(tables[r, 1, (n - 1) // PAGE])
            expected[v_page, :, rem:, :] = 0
    assert torch.equal(after, expected)


def test_batch_size_zero_is_a_no_op():
    pool, tables = _pool_and_tables([5], "cpu")
    before = pool.view(torch.uint8).clone()
    _zero_context_v_tails(pool, tables, torch.tensor([5], dtype=torch.int32), 0, PAGE)
    assert torch.equal(pool.view(torch.uint8), before)
