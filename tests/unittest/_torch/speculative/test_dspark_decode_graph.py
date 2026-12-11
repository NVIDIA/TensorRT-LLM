# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.speculative.dspark_decode_graph import (
    DecodeGraphInputs,
    DecodeGraphOutputs,
    DSparkDecodeGraph,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_dspark_decode_graph_advances_and_snapshots_each_step():
    ids = torch.tensor([4, 5, 6], dtype=torch.int32, device="cuda")
    drafts = torch.zeros(2, dtype=torch.int32, device="cuda")
    positions = torch.zeros_like(ids)
    position_offsets = torch.zeros_like(ids)
    kv_len = torch.zeros(1, dtype=torch.int32, device="cuda")
    kv_offsets = torch.zeros_like(kv_len)
    hook_positions = torch.empty_like(positions)
    result = DecodeGraphOutputs(
        tokens=torch.empty_like(ids),
        next_tokens=torch.empty_like(ids),
        draft_tokens=torch.empty_like(drafts),
        accepted=torch.empty_like(kv_len),
    )
    bindings = DecodeGraphInputs(ids, drafts, position_offsets, kv_offsets)

    def decode():
        positions.add_(position_offsets)
        kv_len.add_(kv_offsets)
        torch.add(ids, 1, out=result.next_tokens)
        torch.add(ids, 10, out=result.tokens)
        torch.add(ids[:2], 20, out=result.draft_tokens)
        torch.remainder(ids[:1], 2, out=result.accepted)
        result.accepted.add_(1)

    def refresh():
        torch.add(positions, bindings.position_offsets, out=hook_positions)

    # Warm the CUDA operators before capturing, then launch the regular first step.
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        decode()
        refresh()
    torch.cuda.current_stream().wait_stream(warmup)

    child = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(child):
        decode()
    child.replay()
    chain = DSparkDecodeGraph(child, bindings, result, refresh, followups=7)
    try:
        chain.replay()
        expected = [
            [14 + step, 15 + step, 16 + step, 1 + step % 2, 24 + step, 25 + step]
            for step in range(1, 8)
        ]
        assert chain.rows.tolist() == expected
        assert positions.tolist() == [10, 10, 10]
        assert hook_positions.tolist() == positions.tolist()
        assert kv_len.item() == 10
        assert drafts.tolist() == [30, 31]
    finally:
        chain.close()
