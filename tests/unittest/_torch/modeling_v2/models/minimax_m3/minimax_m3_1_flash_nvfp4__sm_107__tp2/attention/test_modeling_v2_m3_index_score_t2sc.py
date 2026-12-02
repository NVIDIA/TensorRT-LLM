# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_index_score_t2sc entry (T2SC, dispatch.INDEX_SCORE_T2SC_PATH) of the MiniMax-M3.1
sm_107 tp2 target: the TP2 / TP8 MSA index scorer with its pre-wait schedule. The entry's cells at the TP2 per-rank
geometry the target runs it at (2 index heads); they include the target's K7 verify schedules (1 and 2 requests, early
issue) and its T2SC_WIDE schedules (3 and 4 requests, prefetch only).

Every cell is held to the fp32 reference within the bound derived at the comparison (the kernel sums the 128 exact
products of a key in its k-split order).
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_index_score_t2sc import (  # noqa: E501
        PAGE,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_index_score_t2sc import (  # noqa: E501
        m3_index_score_t2sc as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

HEADS = 2  # index heads per rank at TP2 (4 index heads over 2 ranks)
HEAD_DIM = 128


def _inputs(seq_lens, qlen: int, seed: int, dtype=torch.float8_e4m3fn, heads: int = HEADS):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seq_lens)
    max_blocks = (max(seq_lens) + PAGE - 1) // PAGE
    stride = ((max_blocks + 15) // 16) * 16
    pages = batch * max_blocks
    block_table = (
        torch.randperm(pages, device="cuda", generator=g).to(torch.int32).view(batch, max_blocks)
    )
    idx_q = torch.randn(batch * qlen, heads, HEAD_DIM, device="cuda", generator=g).to(dtype)
    index_k = torch.randn(pages, PAGE, HEAD_DIM, device="cuda", generator=g).to(dtype)
    seq = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    return idx_q, index_k, block_table, seq, stride


def _score(stride: int, total_q: int, heads: int = HEADS):
    backing = torch.full(
        (heads, stride, total_q), -float("inf"), device="cuda", dtype=torch.float32
    )
    return backing.transpose(1, 2)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_cells_at_tp2_index_heads(cell) -> None:
    """Every cell's step and schedule at the two index heads per rank the TP2 target runs."""
    spec, heads = cell.spec, HEADS
    qlen = spec["qlen"]
    seed = zlib.crc32(cell.why.encode()) + 1
    idx_q, index_k, block_table, seq, stride = _inputs(spec["seq_lens"], qlen, seed, heads=heads)
    score = _score(stride, idx_q.shape[0], heads)
    args = (idx_q, index_k, block_table, seq, score, qlen, spec["split_k"], spec["early"])
    ref = op.reference(*args)
    op(*args)
    torch.cuda.synchronize()
    # Tolerance: atol=5e-4, rtol=0: each score is the max over a block of 128-term dot products of e4m3 values; the
    # products are exact in fp32 (4 x 4 significant bits), so kernel and reference differ only in the order of the 127
    # fp32 additions. With these randn inputs the partial sums stay below 64 (fp32 ulp 2^-18), so each order is within
    # 127 * 2^-19 = 2.4e-4 of the exact sum, and the two within 4.8e-4. A dropped or misplaced product moves a score by
    # |q_i k_i| ~ 0.6 on average; the -inf entries (unwritten blocks) must match exactly.
    assert_close_to_reference(score, ref, atol=5e-4, rtol=0.0, what="score")


def test_guard_refuses_a_request_past_its_block_table() -> None:
    idx_q, index_k, block_table, seq, stride = _inputs((1000,), 1, 5)
    seq = seq + 4 * PAGE
    with pytest.raises(AssertionError, match="past its block-table row"):
        with validating(op):
            op(idx_q, index_k, block_table, seq, _score(stride + 16, 1), 1, 1536, True)
