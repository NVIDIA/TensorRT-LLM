# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's decode index-score entry (m3_decode_index_score): T2SC (this target's copy of the sm_107
TP2 / TP8 scorer) at one and two requests, the sm_103-derived scorer beyond, both against the fp32 reference (each sums
the 128 exact products of a block row in its own k-split order)."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_decode_index_score import (  # noqa: E501
    m3_decode_index_score as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_index_score import (  # noqa: E501
    PAGE,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

HEADS = 1  # index heads per rank at TP4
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
    # Tolerance: atol=2**-8, rtol=0: every product of two E4M3 values is exact in fp32, so kernel and reference differ
    # only in the order they add the 128 products of a key (the kernel by its k-split); each of the <= 127 fp32
    # additions rounds by <= 2**-24 of a partial sum bounded by sum |q_i k_i| (~82 for these randn inputs, < 130 at six
    # sigma), so each side is within 127 * 2**-24 * 130 < 1e-3 of the exact dot and the two within 2e-3; the page max
    # moves by no more than its largest term. Absolute, as the bound scales with sum |q_i k_i|, not the score. A
    # dropped or misplaced product moves a score by ~|q_i k_i| (~0.6), a wrong key or page by far more.
    assert_close_to_reference(out, ref, atol=2**-8, rtol=0.0, what="score")
