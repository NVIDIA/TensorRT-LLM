# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_index_score entry: the MSA index scorer with its pre-wait prefetch.

Every cell is held to the fp32 reference within the tolerance derived at the comparison (the kernel sums the 128 exact
products in its k-split order). The tp8 target runs the prefetching kernel only (spans of more than two requests;
``early`` is never selected), so that is the schedule driven here.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention.m3_index_score import (  # noqa: E501
    PAGE,
    SPLIT_K,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention.m3_index_score import (  # noqa: E501
    m3_index_score as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

assert torch.cuda.is_available(), "m3_index_score requires a CUDA device"

HEADS = 1  # index heads per rank at TP8
HEAD_DIM = 128


def _inputs(seq_lens, qlen: int, seed: int, dtype=torch.float8_e4m3fn):
    # FP8 only: the target declines any other indexer_kv_dtype at load (modeling._validate_runtime).
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seq_lens)
    max_blocks = (max(seq_lens) + PAGE - 1) // PAGE
    stride = ((max_blocks + 15) // 16) * 16
    pages = batch * max_blocks
    block_table = (
        torch.randperm(pages, device="cuda", generator=g).to(torch.int32).view(batch, max_blocks)
    )
    idx_q = torch.randn(batch * qlen, HEADS, HEAD_DIM, device="cuda", generator=g).to(dtype)
    index_k = torch.randn(pages, PAGE, HEAD_DIM, device="cuda", generator=g).to(dtype)
    seq = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    return idx_q, index_k, block_table, seq, stride


def _score(stride: int, total_q: int):
    backing = torch.full(
        (HEADS, stride, total_q), -float("inf"), device="cuda", dtype=torch.float32
    )
    return backing.transpose(1, 2)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    qlen = spec["qlen"]
    idx_q, index_k, block_table, seq, stride = _inputs(
        spec["seq_lens"], qlen, zlib.crc32(cell.why.encode())
    )
    score = _score(stride, idx_q.shape[0])
    args = (idx_q, index_k, block_table, seq, score, qlen, SPLIT_K, spec["early"])
    certifying(op)
    ref = op.reference(*args)
    op(*args)
    torch.cuda.synchronize()
    # Tolerance: atol=2^-9, rtol=0. A score is the page maximum of 128-term dot products of E4M3 values; each product
    # is exact in FP32 (4-bit significands), so kernel and reference differ only in the FP32 summation order: each sum
    # is within 127 x 2^-24 x sum|q_d k_d| of the exact one, and with N(0, 1) rows sum|q_d k_d| is about 128 x 2/pi
    # (~82, well under 120 on any row of the cells), so the two are within 2 x 127 x 2^-24 x 120 < 2^-9. The page
    # maximum adds no rounding. Unwritten entries are -inf on both sides. A wrong page or a dropped key moves a score
    # by a product's magnitude (~1).
    assert_close_to_reference(score, ref, atol=2.0**-9, rtol=0.0, what="scores")


def test_guard_refuses_a_request_past_its_block_table() -> None:
    idx_q, index_k, block_table, seq, stride = _inputs((1000,), 1, 5)
    seq = seq + 4 * PAGE
    with pytest.raises(AssertionError, match="past its block-table row"):
        with validating(op):
            op(idx_q, index_k, block_table, seq, _score(stride + 16, 1), 1, SPLIT_K, False)
