# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the multicast all-reduce + RMSNorm entries' certification matrix.

Covers both ``m3_mc_allreduce_norm`` and ``m3_mc_finalize_allreduce_norm`` (one
kernel, one exchange protocol). The matrix is ``_m3_mc_allreduce_norm_op_matrix.py``
beside this file, its own launcher; it drives every cell of each entry's
``CELLS`` against the entry's ``reference``. See ``_rank_job`` for why.

The tp8 target runs these entries at 8 ranks over two trays, which a single-node
job cannot form. The world size is a runtime argument of the kernel and no cell's
spec names one, so the matrix certifies every cell at each world size of
``_rank_job.WORLD_SIZES`` the node's devices can form (2 and 4 on a 4-device tray,
8 on an 8-device node) and skips the others; it does not emulate the two-tray group.
"""

import _rank_job
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.comm.m3_mc_finalize_allreduce_norm import (  # noqa: E501
    finalize_partial,
)

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


# Besides both multicast all-reduce + RMSNorm entries' CELLS against their reference (the op's reference test):
# MV2-EXCEPTION(unit-test): behavior across ranks and ops that no op's reference test covers: the exchange's per-CTA
# parities advance across eager calls and graph replays on every rank at once (two boundaries in one graph), the Eagle3
# capture norm written in the boundary, the target's bucket wrappers and the guards (each comparison's tolerance is
# derived in the launcher)
# Spawns one rank process per device of the world size; under xdist workers would fight for them.
@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", _rank_job.WORLD_SIZES, ids=lambda w: f"world{w}")
def test_m3_mc_allreduce_norm_op_matrix(world_size) -> None:
    _rank_job.run("m3_mc_allreduce_norm", world_size)


def test_finalize_partial_rounds_the_routed_sum_before_the_shared_expert() -> None:
    """As stock: the finalized routed output is BF16, and the shared expert is added to it (shared.add_(routed)).
    Four routed rows of 1.0 at FP32 routing weight 0.2509765625 sum to 1.00390625, which rounds to BF16 1.0; plus the
    shared -1 that is 0, where adding before the rounding would leave 0.00390625."""
    fc2 = torch.ones((4, 8), dtype=torch.bfloat16)
    perm = torch.arange(4, dtype=torch.int32).view(1, 4)
    scales = torch.full((1, 4), 0.2509765625, dtype=torch.float32)
    shared = torch.full((1, 8), -1.0, dtype=torch.bfloat16)
    out = finalize_partial(fc2, perm, scales, shared)
    # Tolerance: atol=2**-10, rtol=0: rounding the routed sum to BF16 first gives exactly 0; adding the shared expert
    # before the rounding gives 2**-8, which the bound rejects.
    torch.testing.assert_close(out, torch.zeros(1, 8, dtype=torch.bfloat16), atol=2**-10, rtol=0)
