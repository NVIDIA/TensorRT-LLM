# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``m3_mc_finalize_allreduce_norm`` entry's reference partial, checked without a collective.

Its cells are certified, with ``m3_mc_allreduce_norm``'s (one kernel, one exchange protocol), by the 4-rank matrix
``_m3_mc_allreduce_norm_op_matrix.py`` that ``test_modeling_v2_m3_mc_allreduce_norm_op_matrix.py`` runs.
"""

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.comm.m3_mc_finalize_allreduce_norm import (  # noqa: E501
    finalize_partial,
)


def test_finalize_partial_rounds_the_routed_sum_before_the_shared_expert() -> None:
    """As stock: the finalized routed output is BF16, and the shared expert is added to it (shared.add_(routed)).
    Four routed rows of 1.0 at FP32 routing weight 0.2509765625 sum to 1.00390625, which rounds to BF16 1.0; plus the
    shared -1 that is 0, where adding before the rounding would leave 0.00390625."""
    fc2 = torch.ones((4, 8), dtype=torch.bfloat16)
    perm = torch.arange(4, dtype=torch.int32).view(1, 4)
    scales = torch.full((1, 4), 0.2509765625, dtype=torch.float32)
    shared = torch.full((1, 8), -1.0, dtype=torch.bfloat16)
    out = finalize_partial(fc2, perm, scales, shared)
    routed = finalize_partial(fc2, perm, scales, None)
    # Tolerance: exact; a test of the reference's rounding point on values chosen exactly representable: the two
    # orders give 0 and 0.00390625, so only the stock order passes.
    assert torch.equal(out, shared.clone().add_(routed))
    assert torch.equal(out, torch.zeros(1, 8, dtype=torch.bfloat16))
