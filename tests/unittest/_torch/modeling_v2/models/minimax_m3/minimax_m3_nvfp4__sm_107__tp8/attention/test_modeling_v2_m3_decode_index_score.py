# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: it tests this ModelCore's own op (see the op's header for how it differs and why it is separate).
"""GPU test for this target's decode index-score entry (m3_decode_index_score): this target's scorer up to 2 requests,
the in-tree CuTe DSL scorer beyond, both against the fp32 reference (a few fp32 ulps: each sums the 128 exact products
of a block row in its own k-split order)."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_decode_index_score import (  # noqa: E501
    m3_decode_index_score as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_index_score import (  # noqa: E501
    PAGE,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

HEADS = 1  # index heads per rank at TP8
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
    certifying(op)
    ref = op.reference(*args)
    out = op(*args)
    torch.cuda.synchronize()
    assert out is args[4]
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)
