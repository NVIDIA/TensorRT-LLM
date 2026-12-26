# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU formula test and SM107 GPU selector-contract test for the sm_107 dep target's
per-row decode selection lengths (`_selection_lengths`, `dsa_indexer_topk_decode`)."""

from __future__ import annotations

import os

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (  # noqa: E501
    CompiledDecodeTopkSelector,
    build_decode_topk_selector,
    dsa_indexer_topk_decode,
)
from tensorrt_llm._utils import get_sm_version

TOPK = 2048
AUX_BLOCKS = 10
POISON = 1.0e30


def _kv_lens(next_n: int, batch: int, width: int) -> list[int]:
    base = [next_n] * 4 + [
        next_n + 1,
        100,
        TOPK - 1,
        TOPK,
        TOPK + 1,
        TOPK + next_n - 1,
        TOPK + next_n,
        4096,
        12345,
        width // 3,
        width - 1,
        width,
    ]
    return (base * 2)[:batch]


def _selector(width: int, dev: int) -> CompiledDecodeTopkSelector:
    return build_decode_topk_selector(
        dev,
        width,
        TOPK,
        use_pdl=os.environ.get("TRTLLM_ENABLE_PDL") != "0",
        verify_columns=M._TOPK_VERIFY_COLUMNS,
        verify_rows=M._TOPK_VERIFY_ROWS,
    )


@pytest.mark.cpu_only
def test_selection_lengths_formula() -> None:
    kv = torch.tensor([3, 4, 5, 2049, 9000], dtype=torch.int32)
    got = M._selection_lengths(kv, 4, TOPK)
    want = [max(0, min(k - 4 + t + 1, TOPK)) for k in kv.tolist() for t in range(4)]
    assert got.tolist() == want and got.dtype == torch.int32
    assert M._selection_lengths(kv, 1, TOPK).tolist() == [3, 4, 5, 2048, 2048]


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="requires VR200/SM107",
)
@pytest.mark.parametrize("width", [32768, 262144])
@pytest.mark.parametrize("batch", [16, 24])
@pytest.mark.parametrize("next_n", [1, 4])
def test_decode_selector_contract(next_n: int, batch: int, width: int) -> None:
    """Clauses C1-C5: prefix-packed valid count == `_selection_lengths`, -1 suffix, causal
    distinct indices, and exact padding-dummy selection."""
    dev = torch.cuda.current_device()
    sel = _selector(width, dev)
    g = torch.Generator(device="cuda").manual_seed(next_n * 1000 + batch + width)
    lens = _kv_lens(next_n, batch, width)
    kv = torch.tensor(lens, dtype=torch.int32, device="cuda")
    rows = batch * next_n
    ends = (kv.unsqueeze(1) - next_n + 1 + torch.arange(next_n, device="cuda")).view(-1)
    past = torch.arange(width, device="cuda").unsqueeze(0) >= ends.unsqueeze(1)
    length = M._selection_lengths(kv, next_n, TOPK)
    col = torch.arange(TOPK, device="cuda")
    head = col.unsqueeze(0) < length.unsqueeze(1)
    for draw in ("random", "tied", "relu"):
        logits = torch.randn(rows, width, generator=g, device="cuda")
        if draw == "tied":
            logits = torch.round(logits)
        elif draw == "relu":
            logits = torch.relu(logits - 1.5)
        logits.masked_fill_(past, POISON)
        idx = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        aux_i = torch.empty((rows, AUX_BLOCKS, TOPK), dtype=torch.int32, device="cuda")
        aux_l = torch.empty((rows, AUX_BLOCKS, TOPK), dtype=torch.float32, device="cuda")
        dsa_indexer_topk_decode(logits, kv, idx, next_n, aux_i, aux_l, selector=sel)
        valid = idx >= 0
        what = f"{draw}, next_n={next_n}, batch={batch}, width={width}"
        assert torch.equal(valid.sum(1).int(), length), f"C1 count: {what}"
        assert bool(valid[head].all()), f"C2 prefix-packed: {what}"
        assert bool((idx[~head] == -1).all()), f"C3 -1 fill: {what}"
        for r in range(rows):
            s = idx[r, : int(length[r])]
            assert bool((s < ends[r]).all()) and s.unique().numel() == s.numel(), f"C4: {what}"
        for b in range(4):
            for t in range(next_n):
                got = idx[b * next_n + t, : t + 1].sort().values
                assert got.tolist() == list(range(t + 1)), f"C5 dummy {b}/{t}: {what}"
