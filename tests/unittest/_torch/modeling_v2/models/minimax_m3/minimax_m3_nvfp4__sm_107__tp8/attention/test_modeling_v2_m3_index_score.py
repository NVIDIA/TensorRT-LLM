# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_index_score entry: the MSA index scorer with its pre-wait schedule.

Every cell, with an FP8 and a BF16 index (``indexer_kv_dtype``), is held to the fp32 reference (true fp32 matmul)
within the bound of two fp32 sums of the same 128 exact products in different orders.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_index_score import (  # noqa: E501
    PAGE,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_index_score import (  # noqa: E501
    m3_index_score as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.m3_index_score import (  # noqa: E501
    IndexScoreRunner as TargetIndexScoreRunner,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_index_score requires a CUDA device", allow_module_level=True)

HEADS = 1  # index heads per rank at TP8 (4 over 4 KV groups, each group on a rank pair)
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


@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8_index", "bf16_index"]
)
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, dtype, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    qlen = spec["qlen"]
    idx_q, index_k, block_table, seq, stride = _inputs(
        spec["seq_lens"], qlen, zlib.crc32(cell.why.encode()), dtype
    )
    score = _score(stride, idx_q.shape[0])
    assert spec["heads"] == HEADS
    args = (idx_q, index_k, block_table, seq, score, qlen, spec["split_k"], spec["early"])
    certifying(op)
    ref = op.reference(*args, runner=TargetIndexScoreRunner)
    op(*args, runner=TargetIndexScoreRunner)
    torch.cuda.synchronize()
    # Tolerance: atol=2**-9, rtol=0: an FP8 or BF16 product is exact in fp32 and kernel and reference sum the same
    # 128 products in different orders, each within 127 * 2**-24 * sum|p| of the exact sum; for these N(0, 1)
    # operands sum|p| is about 128 * 0.64 = 82 and below 125 over every block of the longest cell, so the two
    # differ by at most 2 * 127 * 2**-24 * 125 = 1.9e-3 < 2**-9 (and a max over positions moves by no more). One
    # dropped product (about 0.64) or a wrong block is hundreds of times larger. -inf entries must match.
    assert_close_to_reference(score, ref, atol=2**-9, rtol=0.0, what="score")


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
