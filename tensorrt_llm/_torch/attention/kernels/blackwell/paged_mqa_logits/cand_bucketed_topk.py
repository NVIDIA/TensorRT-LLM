# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl


def try_cand_bucketed_topk_(
    logits: torch.Tensor,
    valid_pages: torch.Tensor,
    visible: torch.Tensor,
    output: torch.Tensor,
    page_rows: int,
) -> bool:
    """Use the SM103 FP32 selector for short CSA2 fused decode rows."""
    from ....backends.sparse.csa2.sm103_support import sm103_indexer_supported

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
