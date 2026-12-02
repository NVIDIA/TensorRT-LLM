# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Who finalizes the wide target's MoE at each generic row count: past the decode rows, up to
GENERIC_MC_FINALIZE_MAX_TOKENS, the finalize (+ the shared expert) folds into the boundary's multicast all-reduce
(the targets' ``_moe_boundary``); from MOE_TRITON_FINALIZE_MIN_TOKENS, ops/m3_moe_finalize finalizes it.
The two ranges meet with no gap and no overlap.

CPU only: nothing here launches a kernel.
"""

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
    m3_mc_allreduce,
)


def _fold_cap() -> int:
    return min(dispatch.GENERIC_MC_FINALIZE_MAX_TOKENS, m3_mc_allreduce.FINALIZE_MAX_TOKENS)


def test_the_fold_and_the_triton_finalize_meet_inside_the_finalize_kernel() -> None:
    """The fold stays inside the finalize kernel's rows, and the Triton finalize starts on the first row past it (an
    overlap would finalize twice)."""
    assert dispatch.GENERIC_MC_FINALIZE_MAX_TOKENS <= m3_mc_allreduce.FINALIZE_MAX_TOKENS
    assert dispatch.DECODE_MAX_TOKENS < _fold_cap()
    assert dispatch.MOE_TRITON_FINALIZE_MIN_TOKENS == _fold_cap() + 1
