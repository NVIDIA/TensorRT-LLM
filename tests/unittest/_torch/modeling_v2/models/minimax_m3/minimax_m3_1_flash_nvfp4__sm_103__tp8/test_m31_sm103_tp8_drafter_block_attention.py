# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter block's split-KV windowed attention of the tp8 ModelCore (`DFlashWorker.enable_block_attention`) on
one sm_103 GPU:

* against a float64 attention over the stock key set (the causal left window, plus the later block keys on a
  non-causal windowed layer) within bf16 rounding: its summation order differs from the trtllm-gen decode + later-key
  merge, so it is not bitwise that pair;
* the pre-wait decode (taken after the q | k | v epilogue GEMV) against the plain decode, bit for bit.
"""

import importlib

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the drafter kernels launch with PDL on SM100-family GPUs",
)

_TP8 = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8"
HEADS, KV_HEADS, HD, PAGE, BLK = 8, 1, 128, 32, 7


@pytest.fixture(scope="module")
def swa():
    return importlib.import_module(f"{_TP8}.ops.attention.m3_draft_swa_decode")


def _inputs(batch: int, cached: list, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages_per = -(-(max(cached) + BLK) // PAGE)
    pages = batch * pages_per + 3
    cache = torch.randn(pages, 2, KV_HEADS, PAGE, HD, device="cuda", generator=g).to(torch.bfloat16)
    tables = torch.randperm(pages, device="cuda", generator=g)[: batch * pages_per].to(torch.int32)
    q = torch.randn(batch * BLK, HEADS * HD, device="cuda", generator=g).to(torch.bfloat16)
    seq_lens = torch.tensor([c + BLK for c in cached], dtype=torch.int32, device="cuda")
    return q, cache, tables.view(batch, pages_per).contiguous(), seq_lens


def _reference(q, cache, tables, seq_lens, scale, window_left, window_right, causal):
    """float64 attention of each block row over its stock key set: [B * blk, H * 128]."""
    out = torch.zeros(q.shape[0], HEADS * HD, dtype=torch.float64, device=q.device)
    group = HEADS // KV_HEADS
    for b in range(tables.shape[0]):
        end = int(seq_lens[b])
        s = end - BLK
        t = torch.arange(max(0, s - window_left), end, device=q.device)
        pages = tables[b, t // PAGE].long()
        keys = cache[pages, 0, :, t % PAGE].double()
        vals = cache[pages, 1, :, t % PAGE].double()
        for j in range(BLK):
            qp = s + j
            hi = (
                qp if causal else (end - 1 if window_right < 0 else min(end - 1, qp + window_right))
            )
            sel = (t >= max(0, qp - window_left)) & (t <= hi)
            for h in range(HEADS):
                qv = q[b * BLK + j, h * HD : (h + 1) * HD].double()
                w = torch.softmax((keys[sel, h // group] @ qv) * scale, 0)
                out[b * BLK + j, h * HD : (h + 1) * HD] = w @ vals[sel, h // group]
    return out


@pytest.mark.parametrize(
    "batch, cached, window, causal",
    [
        (
            1,
            [5000],
            (4096, -1),
            False,
        ),  # the drafter's sliding layers: left window, every later block key
        (1, [300], (4096, 2), False),  # a short context, later keys bounded on the right
        (2, [4100, 77], (1024, -1), True),  # a causal windowed layer, two requests
    ],
)
def test_block_attention_matches_float64(swa, batch, cached, window, causal):
    q, cache, tables, seq_lens = _inputs(batch, cached, seed=sum(cached))
    out = torch.empty_like(q)
    scale = HD**-0.5
    assert swa.m3_draft_swa_decode(
        q, cache, tables, seq_lens, out, BLK, HEADS, scale, window[0], window[1], causal
    )
    ref = _reference(q, cache, tables, seq_lens, scale, window[0], window[1], causal)
    torch.testing.assert_close(out.double(), ref, atol=1e-2, rtol=1e-2)


def test_prewait_decode_equals_the_plain_decode(swa):
    q, cache, tables, seq_lens = _inputs(1, [5000], seed=3)
    plain, early = torch.empty_like(q), torch.empty_like(q)
    args = (cache, tables, seq_lens)
    assert swa.m3_draft_swa_decode(q, *args, plain, BLK, HEADS, HD**-0.5, 4096, -1, False)
    assert swa.m3_draft_swa_decode(
        q, *args, early, BLK, HEADS, HD**-0.5, 4096, -1, False, prewait=True
    )
    assert torch.equal(plain.view(torch.int16), early.view(torch.int16))
