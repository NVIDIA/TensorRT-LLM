# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's generation-step router entry (ops/moe/m3_decode_router): the TF32 tensor-core router at
9..16 rows (with 16-CTA clusters), the fp32 linear at every other row count."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.moe.m3_decode_router import (  # noqa: E501
    m3_decode_router as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.moe.m3_decode_router import (  # noqa: E501
    takes_tc,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Tensor-core rows: logits within 64 fp32 ulps of each row's largest logit element-wise and 8 in relative RMS of
    the TF32-rounded reference (the family router test's band). Linear rows: within 8192 / 2048 ulps of a true fp32
    product (``m3_fp32_linear``'s band: torch's default matmul precision on this hardware may be TF32). A cell on the
    tensor-core rows of a device without 16-CTA clusters is driven as the target would: ``tc`` False."""
    spec = cell.spec
    tc = spec["tc"] and bool(family_ops().minimax_m3_router_tc_cluster16(spec["k"]))
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    h = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda") * 2.0).to(torch.bfloat16)
    w = torch.randn(spec["e"], spec["k"], generator=g, device="cuda") * 0.02
    args = (h, w, False, tc)
    with validating(op):
        logits = op(*args)
    ref = op.reference(*args)
    assert logits.dtype == torch.float32 and logits.shape == (spec["m"], spec["e"])
    if takes_tc(h, tc):
        assert_within_ulp(logits, ref, element_ulp=64.0, rms_ulp=8.0)
    else:
        assert_within_ulp(logits, ref, element_ulp=8192.0, rms_ulp=2048.0)
