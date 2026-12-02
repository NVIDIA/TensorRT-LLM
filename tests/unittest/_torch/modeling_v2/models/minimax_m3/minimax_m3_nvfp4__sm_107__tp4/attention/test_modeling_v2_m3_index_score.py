# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_index_score entry: the MSA index scorer with its pre-wait schedule.

Every cell (plus the 2-request early-issue steps and the BF16 index this target also runs) is held to the fp32
reference (the kernel sums the 128 exact products in its k-split order).
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_index_score import (  # noqa: E501
    PAGE,
    SPLIT_K,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_index_score import (  # noqa: E501
    m3_index_score as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.m3_index_score import (  # noqa: E501
    IndexScoreRunner as TargetIndexScoreRunner,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_index_score requires a CUDA device", allow_module_level=True)

HEADS = 1  # index heads per rank at TP4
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


# The 2-request decode step also runs the early-issue kernel on this target (dispatch.INDEX_SCORE_EARLY_MAX_REQUESTS).
# The op file is the sm_103 copy (test_modeling_v2_m3_tp4_drift), so these cases live here; so do the BF16 index
# cases (the op takes FP8 or BF16 q and index-K).
_EXTRA = (
    (
        "two requests verifying 1 + 3 rows each over 20000 and 3000 tokens: early issue",
        dict(seq_lens=(20000, 3000), qlen=4, early=True),
    ),
    (
        "two requests: one past 512 blocks (its CTAs loop), one whose early tiles are drained",
        dict(seq_lens=(70000, 129), qlen=4, early=True),
    ),
    (
        "BF16 index, one request of 5000 tokens: early issue",
        dict(seq_lens=(5000,), qlen=4, early=True, bf16=True),
    ),
    (
        "BF16 index, one request of 5000 tokens: prefetch",
        dict(seq_lens=(5000,), qlen=4, early=False, bf16=True),
    ),
)
_CASES = tuple((c.why, c.spec) for c in op.CELLS) + _EXTRA


@pytest.mark.parametrize("why,spec", _CASES, ids=[w[:44] for w, _ in _CASES])
def test_certified_cells(why, spec, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    qlen = spec["qlen"]
    dtype = torch.bfloat16 if spec.get("bf16") else torch.float8_e4m3fn
    idx_q, index_k, block_table, seq, stride = _inputs(
        spec["seq_lens"], qlen, zlib.crc32(why.encode()), dtype=dtype
    )
    score = _score(stride, idx_q.shape[0])
    args = (idx_q, index_k, block_table, seq, score, qlen, SPLIT_K, spec["early"])
    certifying(op)
    ref = op.reference(*args, runner=TargetIndexScoreRunner)
    op(*args, runner=TargetIndexScoreRunner)
    torch.cuda.synchronize()
    # Tolerance: atol=2**-8, rtol=0: every product of two E4M3 (or two BF16) values is exact in fp32, so kernel and
    # reference differ only in the order they add the 128 products of a key (the kernel by its k-split); each of the
    # <= 127 fp32 additions rounds by <= 2**-24 of a partial sum bounded by sum |q_i k_i| (~82 for these randn inputs,
    # < 130 at six sigma), so each side is within 127 * 2**-24 * 130 < 1e-3 of the exact dot and the two within 2e-3;
    # the page max moves by no more than its largest term. Absolute, as the bound scales with sum |q_i k_i|, not the
    # score. A dropped or misplaced product moves a score by ~|q_i k_i| (~0.6), a wrong key or page by far more.
    assert_close_to_reference(score, ref, atol=2**-8, rtol=0.0, what="score")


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
                SPLIT_K,
                True,
                runner=TargetIndexScoreRunner,
            )
