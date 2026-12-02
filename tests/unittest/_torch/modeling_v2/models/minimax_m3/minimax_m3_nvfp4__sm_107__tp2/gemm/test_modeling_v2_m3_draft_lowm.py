# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_draft_lowm entry: the Eagle3 drafter's BF16 linears on FlashInfer's fixed-tactic low-M
kernels (direct SIMT and split-K tensor-core), at the TP2 drafter shards, at the rows its table certifies.

Every cell is held to the fp64 reference within the derived band; a launch without PDL gives the same bits; a
strided activation is refused (the kernels read it as contiguous). The checks are the family-level
``_m3_draft_lowm_cases``.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm.m3_draft_lowm import (  # noqa: E501
    m3_draft_lowm as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm.m3_draft_lowm import (  # noqa: E501
    tactic_for,
)

__extra_import_path__ = ["../../../..", "../../ops/gemm"]
from _m3_draft_lowm_cases import (  # noqa: E402 — needs the path declared above
    check_certified_cell,
    check_strided_activation_refused,
)
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_draft_lowm requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    check_certified_cell(op, tactic_for, cell, certifying)


def test_guard_refuses_a_strided_activation() -> None:
    check_strided_activation_refused(op, tactic_for, 6144, 4096)
