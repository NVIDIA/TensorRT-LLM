# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's decode index-score entry (m3_decode_index_score): the T2SC scorer at 1 and 2 requests
(token-major where the long-row selects read the buffer), the family scorer beyond, against the fp32 reference (a few
fp32 ulps: each sums the 128 exact products of a block row in its own k-split order)."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.attention.m3_decode_index_score import (  # noqa: E501
        m3_decode_index_score as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.attention.m3_index_score_t2sc import (  # noqa: E501
        PAGE,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

HEADS = 1  # index heads per rank at TP4 (4 index heads over 4 KV groups)
HEAD_DIM = 128


def _inputs(seq_lens, qlen: int, blocks: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seq_lens)
    max_blocks = (max(seq_lens) + PAGE - 1) // PAGE
    assert max_blocks <= blocks
    pages = batch * max_blocks
    block_table = (
        torch.randperm(pages, device="cuda", generator=g).to(torch.int32).view(batch, max_blocks)
    )
    idx_q = torch.randn(batch * qlen, HEADS, HEAD_DIM, device="cuda", generator=g).to(
        torch.float8_e4m3fn
    )
    index_k = torch.randn(pages, PAGE, HEAD_DIM, device="cuda", generator=g).to(torch.float8_e4m3fn)
    seq = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    # The metadata store's contiguous [heads, blocks, tokens] view (worst-case width), unwritten entries -inf.
    score = torch.full(
        (HEADS, blocks, batch * qlen), -float("inf"), device="cuda", dtype=torch.float32
    )
    return idx_q, index_k, block_table, seq, score


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    qlen = spec["qlen"]
    idx_q, index_k, block_table, seq, score = _inputs(
        spec["seq_lens"], qlen, spec["blocks"], zlib.crc32(cell.why.encode()) % 2**31
    )
    args = (idx_q, index_k, block_table, seq, score, qlen, spec["kv_heads"])
    certifying(op)
    ref = op.reference(*args)
    out = op(*args)
    torch.cuda.synchronize()
    # The scores are written into the store (the graph-stable buffer the selects read), whichever backing.
    assert out.untyped_storage().data_ptr() == score.untyped_storage().data_ptr()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)
