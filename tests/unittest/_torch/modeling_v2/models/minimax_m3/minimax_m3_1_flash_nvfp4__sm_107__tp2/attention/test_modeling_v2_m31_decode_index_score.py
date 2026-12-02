# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's decode index-score entry (m31_decode_index_score): T2SC up to 4 requests, the in-tree
CuTe DSL scorer from 5 requests on steps of 33 rows or more, the split-512 scorer on narrower 5+-request steps, every
cell against the fp32 reference (a few fp32 ulps: each kernel sums the 128 exact products of a block row in its own
k-split order)."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m31_decode_index_score import (  # noqa: E501
        m31_decode_index_score as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m31_decode_index_score import (  # noqa: E501
        scorer_path,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

PAGE = 128
HEADS = 2  # index heads per rank at TP2 (4 index heads over 2 ranks)
HEAD_DIM = 128


def _inputs(seq_lens, qlen: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seq_lens)
    max_blocks = (max(seq_lens) + PAGE - 1) // PAGE
    stride = ((max_blocks + 15) // 16) * 16
    pages = batch * max_blocks
    block_table = (
        torch.randperm(pages, device="cuda", generator=g).to(torch.int32).view(batch, max_blocks)
    )
    idx_q = torch.randn(batch * qlen, HEADS, HEAD_DIM, device="cuda", generator=g).to(
        torch.float8_e4m3fn
    )
    index_k = torch.randn(pages, PAGE, HEAD_DIM, device="cuda", generator=g).to(torch.float8_e4m3fn)
    seq = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    score = torch.full(
        (HEADS, stride, batch * qlen), -float("inf"), device="cuda", dtype=torch.float32
    ).transpose(1, 2)
    return idx_q, index_k, block_table, seq, score


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    qlen = spec["qlen"]
    args = (*_inputs(spec["seq_lens"], qlen, zlib.crc32(cell.why.encode())), qlen)
    # Each path's cells drive that path (the cell's words name it).
    path = scorer_path(len(spec["seq_lens"]), len(spec["seq_lens"]) * qlen)
    assert {"t2sc": "T2SC", "in_tree": "in-tree", "split512": "split-512"}[path] in cell.why
    certifying(op)
    ref = op.reference(*args)
    out = op(*args)
    torch.cuda.synchronize()
    assert out is args[4]
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)
