# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the shared split-K low-M GEMM kernel (kernels/gemm/m3_lowm_splitk) as this target's drafter runs it:
the gemm/m3_draft_lowm entry with ``own_splitk`` (modeling's M3Eagle3Draft._lowm_linear passes it on every call), at
each of the entry's certified cells that a split-K tactic serves, with PDL on as the target launches it
(TRTLLM_ENABLE_PDL defaults to on), against the entry's fp64 reference. gemm/test_modeling_v2_m3_draft_lowm.py drives
the entry's cells without ``own_splitk`` (FlashInfer's split-K kernel)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm.m3_draft_lowm import (  # noqa: E501
    m3_draft_lowm as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm.m3_draft_lowm import (  # noqa: E501
    tactic_for,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_lowm_splitk requires a CUDA device", allow_module_level=True)

# The entry's certified cells that a split-K tactic serves.
SPLIT_K_CELLS = [c for c in op.CELLS if tactic_for(*c.spec["nk"], c.spec["m"])[0] == "s"]


# Tolerance: element_ulp=2 (BF16 ulps of the row's largest magnitude), rms_ulp=0.1 (assert_within_ulp: the outputs
# cancel toward zero, so a per-element rtol does not fit). Kernel and reference multiply the same BF16 operands (each
# product exact in fp32); the kernel sums in fp32 (tensor-core blocks, then the split_k partials), the reference in
# fp64, and both round once to BF16. With w ~ N(0, 1 / K) and x ~ N(0, 1) the outputs are O(1) and the fp32 order
# difference is about sqrt(K) * 2^-24 of the O(1) partial sums (~6e-6 at K = 9216), far below half a BF16 ulp (2^-9 at
# magnitude 1), so the two roundings differ by at most one ulp of the element -- up to two units of the row scale for
# an element in its row maximum's binade -- and only where the sum sits that close to a rounding boundary, a few in ten
# thousand elements, hence 0.1 ulp RMS. The same band as the entry's own test (_m3_draft_lowm_cases); a dropped split
# partial or a wrong layout is O(1) off, hundreds of ulps.
@pytest.mark.parametrize("cell", SPLIT_K_CELLS, ids=[c.why[:44] for c in SPLIT_K_CELLS])
def test_certified_cells_on_the_shared_split_k_kernel(cell, certifying) -> None:  # noqa: F811
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    kind, tactic = tactic_for(n, k, m)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    args = (x, w, out, kind, tactic, True, True)  # use_pdl, own_splitk: as modeling calls the entry
    certifying(op)
    assert op(*args) is out
    assert_within_ulp(out, op.reference(*args), element_ulp=2.0, rms_ulp=0.1)
