# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_index_score entry (the MSA index scorer with its pre-wait schedule) of the
MiniMax-M3.1-Flash sm_107 tp2 and tp4 targets: the entry's cells of both targets, each at its index heads per rank
(tp2: 2, tp4: 1), and the tp2 target's steps the cells do not declare (the K7 verify rows of decode query length 8, the
two-request early-issue step, a BF16 index).

Every case is held to the fp32 reference within the tolerance derived at the comparison.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_index_score import (  # noqa: E501
        PAGE,
        SPLIT_K,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_index_score import (  # noqa: E501
        m3_index_score as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the sm_107 targets run on SM107 only",
)

HEAD_DIM = 128
# Index heads per rank of each target (4 index heads over the ranks).
_TARGET_HEADS = {2: 2, 4: 1}
FP8 = torch.float8_e4m3fn

# (why, tp, seq_lens, qlen, early, dtype, seed): every target's cells, then the tp2 steps no cell declares.
CASES = [
    (c.why, tp, c.spec["seq_lens"], c.spec["qlen"], c.spec["early"], FP8, None)
    for tp, cells in op.CELLS_BY_TP.items()
    for c in cells
]
# The K7 verify steps at TP2 (8 query rows per request, two index heads: 16 rows of the kernel's 32-row Q block).
CASES += [
    (
        "one request verifying 1 + 7 rows over 165521 tokens: early issue",
        2,
        (165521,),
        8,
        True,
        FP8,
        None,
    ),
    ("two requests verifying 1 + 7 rows each: early issue", 2, (165521, 20000), 8, True, FP8, None),
    (
        "four requests verifying 1 + 7 rows each: the prefetching kernel",
        2,
        (165521, 3000, 129, 70000),
        8,
        False,
        FP8,
        None,
    ),
]
# The 2-request decode step also runs the early-issue kernel on the tp2 target.
CASES += [
    (
        "two requests verifying 1 + 3 rows each over 20000 and 3000 tokens",
        2,
        (20000, 3000),
        4,
        True,
        FP8,
        None,
    ),
    (
        "two requests: one past 512 blocks (its CTAs loop), one whose early tiles are drained",
        2,
        (70000, 129),
        4,
        True,
        FP8,
        None,
    ),
]
# A BF16 index, both kernels.
CASES += [
    ("BF16 index, early issue", 2, (5000,), 4, True, torch.bfloat16, 11),
    ("BF16 index, the prefetching kernel", 2, (5000,), 4, False, torch.bfloat16, 11),
]


def _inputs(seq_lens, qlen: int, seed: int, dtype, heads: int):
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


def _score(stride: int, total_q: int, heads: int):
    backing = torch.full(
        (heads, stride, total_q), -float("inf"), device="cuda", dtype=torch.float32
    )
    return backing.transpose(1, 2)


@pytest.mark.parametrize(
    "why,tp,seq_lens,qlen,early,dtype,seed", CASES, ids=[f"tp{c[1]}-{c[0][:44]}" for c in CASES]
)
def test_certified_cells(why, tp, seq_lens, qlen, early, dtype, seed) -> None:
    heads = _TARGET_HEADS[tp]
    seed = zlib.crc32(why.encode()) if seed is None else seed
    idx_q, index_k, block_table, seq, stride = _inputs(seq_lens, qlen, seed, dtype, heads)
    score = _score(stride, idx_q.shape[0], heads)
    args = (idx_q, index_k, block_table, seq, score, qlen, SPLIT_K, early)
    ref = op.reference(*args)
    with validating(op):
        op(*args)
    torch.cuda.synchronize()
    # Tolerance: atol=2**-8, rtol=0. Every product q_i * k_i is exact in fp32 (E4M3 x E4M3 or BF16 x BF16), so the
    # kernel (k-split order) and the reference (matmul order) differ only in the order of the 128-term fp32 sum;
    # each order is within 127 * 2^-24 * sum|q_i k_i| of the exact sum, and sum|q_i k_i| < 256 for these unit-normal
    # inputs (mean 128 * 2/pi = 82, standard deviation about 9), so they differ by less than 2 * 127 * 2^-24 * 256
    # < 2^-8. The block max over the page picks the same element or one within that. Unwritten blocks are -inf on
    # both sides. A dropped product moves a score by about 0.6, a wrong page or row by the score's scale (about 11).
    assert_close_to_reference(score, ref, atol=2**-8, rtol=0.0, what="score")
