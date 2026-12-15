# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from .sm103_support import sm103_indexer_supported


def try_cand_bucketed_topk_(
    logits: torch.Tensor,
    valid_pages: torch.Tensor,
    visible: torch.Tensor,
    output: torch.Tensor,
    page_rows: int,
) -> bool:
    """Select from FP32 ``logits`` with per-row int32 ``visible`` lengths and bool
    ``valid_pages`` flags for pages of ``page_rows`` columns. Write int32 ``output``
    in place on success. Return False when the caller should use CuTe.
    """
    op = getattr(torch.ops.trtllm, "csa2_cand_bucketed_topk_sm103", None)
    if (
        op is None
        or page_rows != 64
        # The CuTe cluster selector is faster once the per-row work exceeds one CTA tile.
        or not 1024 <= logits.shape[1] <= 4096
        or logits.shape[1] % 4
        or valid_pages.shape[1] < (logits.shape[1] + page_rows - 1) // page_rows
        or not sm103_indexer_supported(logits.device)
    ):
        return False
    op(logits, valid_pages, visible, output, get_env_enable_pdl())
    return True
