# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep16 `engram_gate_collapse_norm` against its reference and `engram_gate_fused` + `hc_post_collapse_norm`."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.ops.engram.engram_gate_collapse_norm import (  # noqa: E402,E501
    engram_gate_collapse_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_gate_fused import (  # noqa: E402
    engram_gate_fused,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E402
    hc_post_collapse_norm,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)
HC, D, EPS, NORM_EPS = 4, 5120, 1e-6, 1e-6


def _inputs(cell):
    """The residual, the gathered WKV output, the checkpoint's bf16 norm weights and their FP32 product, the pre mix
    and the attention norm weight."""
    n, gen = cell.spec["n"], gen_for(cell)
    h = torch.randn(n, HC, D, generator=gen, device=DEV).bfloat16()
    kv = torch.randn(n, (HC + 1) * D, generator=gen, device=DEV).bfloat16()
    qw = (torch.rand(HC, D, generator=gen, device=DEV) + 0.5).bfloat16().float()
    kw = (torch.rand(HC, D, generator=gen, device=DEV) + 0.5).bfloat16().float()
    pre = torch.rand(n, HC, generator=gen, device=DEV) + 0.05
    norm_weight = (1 + 0.1 * torch.randn(D, generator=gen, device=DEV)).bfloat16()
    return h, kv, qw, kw, (qw * kw).contiguous(), pre, norm_weight


@pytest.mark.parametrize(
    "cell",
    engram_gate_collapse_norm.CELLS,
    ids=[c.why[:44] for c in engram_gate_collapse_norm.CELLS],
)
@torch.inference_mode()
def test_cells(cell, certifying):  # noqa: F811
    certifying(engram_gate_collapse_norm)
    h, kv, qw, kw, prod, pre, norm_weight = _inputs(cell)
    res, li = engram_gate_collapse_norm(h, kv, prod, EPS, pre, norm_weight, NORM_EPS)
    ref_res, _ = engram_gate_collapse_norm.reference(h, kv, prod, EPS, pre, norm_weight, NORM_EPS)
    assert res.dtype == li.dtype == torch.bfloat16
    assert res.shape == h.shape and li.shape == (h.shape[0], D)
    assert_within_ulp(res, ref_res, element_ulp=2.0, rms_ulp=0.2)
    _, own = hc_post_collapse_norm.reference(None, res, None, None, pre, norm_weight, NORM_EPS)
    assert_within_ulp(li, own, element_ulp=2.0, rms_ulp=0.3)
    gated = engram_gate_fused(h, kv, qw, kw, prod, EPS)
    old_res, old_li = hc_post_collapse_norm(None, gated, None, None, pre, norm_weight, NORM_EPS)
    assert_within_ulp(res, old_res, element_ulp=2.0, rms_ulp=0.2)
    assert_within_ulp(li, old_li, element_ulp=2.0, rms_ulp=0.3)
