# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from .sm103_support import sm103_indexer_supported


def try_fp4_paged_sparse_mqa_logits(
    q: torch.Tensor,
    scales: torch.Tensor,
    pages: torch.Tensor,
    weights: torch.Tensor,
    schedule: torch.Tensor,
    blocks: int,
    sparse_block: int,
) -> torch.Tensor | None:
    """Return BF16 scores for packed int8 FP4 ``q`` of shape [rows, 32, 64],
    int32 ``scales`` and BF16 ``weights`` of shape [rows, 32], and packed uint8
    ``pages`` of shape [pages, 64, 1, 68]. The DeepGEMM ``schedule`` describes
    up to ``blocks`` candidates of ``sparse_block`` tokens per row.
    Return None when the caller should use the stock DeepGEMM scorer.
    """
    op = getattr(torch.ops.trtllm, "csa2_fp4_paged_sparse_mqa_logits_sm103", None)
    if (
        op is None
        or sparse_block != 8
        # Small schedules do not amortize the native tail cursor initialization and claims.
        or blocks != 2048
        # The full-width GB300 sweep showed a gain through 4096 rows.
        or not 1024 <= q.shape[0] <= 4096
        or q.shape[1:] != (32, 64)
        or q.dtype != torch.int8
        or pages.shape[1:] != (64, 1, 68)
        or not 64 * 68 <= pages.stride(0) < 2**31
        or pages.stride(0) % 16
        or not sm103_indexer_supported(q.device)
    ):
        return None

    from tensorrt_llm.deep_gemm import get_num_sms

    with torch.cuda.device(q.device):
        num_sms = get_num_sms()
    if num_sms not in (148, 152):
        return None
    return op(q, scales, pages, weights, schedule, blocks, num_sms, get_env_enable_pdl())
