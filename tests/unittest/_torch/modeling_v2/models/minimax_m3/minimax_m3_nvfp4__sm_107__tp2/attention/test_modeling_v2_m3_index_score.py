# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_index_score entry: the MSA index scorer with its pre-wait schedule.

Every cell is held to the fp32 reference (true fp32 matmul) within the fp32 rounding of the 128-term dot products
(the kernel sums the 128 exact E4M3 products in its k-split order).
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_index_score import (  # noqa: E501
    PAGE,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_index_score import (  # noqa: E501
    m3_index_score as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.m3_index_score import (  # noqa: E501
    IndexScoreRunner as TargetIndexScoreRunner,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_index_score requires a CUDA device", allow_module_level=True)

HEADS = 2  # index heads per rank at TP2
HEAD_DIM = 128


def _inputs(seq_lens, qlen: int, seed: int, dtype=torch.float8_e4m3fn):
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
    assert spec["heads"] == HEADS
    args = (idx_q, index_k, block_table, seq, score, qlen, spec["split_k"], spec["early"])
    certifying(op)
    ref = op.reference(*args, runner=TargetIndexScoreRunner)
    op(*args, runner=TargetIndexScoreRunner)
    torch.cuda.synchronize()
    # Tolerance: atol=1e-4, rtol=1e-5. A score is the max over a block of 128-term dot products of E4M3 values; each
    # product is exact in fp32 (4 x 4 significant bits), so the kernel and the reference differ only in the order of
    # the 127 fp32 additions. The partial sums of these N(0, 1)-sized terms stay below about 32 (fp32 half-ulp 2^-20,
    # about 1e-6), and their random-signed rounding errors grow like sqrt(127) * 1e-6, about 1.1e-5 per side; 1e-4 is
    # several times the two sides' spread, and rtol=1e-5 (about 2^-17) covers the rare large-magnitude score. A wrong
    # block, head or causal mask moves scores by O(1). Rows past a request's blocks are -inf on both sides.
    assert_close_to_reference(score, ref, atol=1e-4, rtol=1e-5, what="score")


def test_guard_refuses_a_request_past_its_block_table() -> None:
    idx_q, index_k, block_table, seq, stride = _inputs((1000,), 1, 5)
    seq = seq + 4 * PAGE
    with pytest.raises(AssertionError, match="past its block-table row"):
        with validating(op):
            op(
                idx_q,
                index_k,
                block_table,
                seq,
                _score(stride + 16, 1),
                1,
                1536,
                True,
                runner=TargetIndexScoreRunner,
            )
