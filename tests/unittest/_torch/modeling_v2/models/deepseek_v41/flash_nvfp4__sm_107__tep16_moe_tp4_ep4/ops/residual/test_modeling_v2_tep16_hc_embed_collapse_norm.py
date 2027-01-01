# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep16 `hc_embed_collapse_norm` against its reference, and bit for bit against the launches it replaces: the
masked `token_embedding`, the stack and `hc_post_collapse_norm`."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.ops.residual.hc_embed_collapse_norm import (  # noqa: E402,E501
    hc_embed_collapse_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.embedding.token_embedding import (  # noqa: E402
    token_embedding,
    token_embedding_create,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E402
    hc_post_collapse_norm,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)
HC, D, VOCAB, NORM_EPS = 4, 5120, 4099, 1e-6


def _inputs(cell):
    """The masked-kernel embedding (signed zeros and subnormals in its rows), the step's ids, the pre mix (layer 0's
    unless the cell asks for a random one) and the attention norm weight."""
    s, gen = cell.spec, gen_for(cell)
    n = s["n"]
    embedding = token_embedding_create(VOCAB, D, torch.bfloat16, masked_kernel=True).to(DEV)
    table = torch.randn(VOCAB, D, generator=gen, device=DEV).bfloat16()
    table[:, :8] = -0.0
    table[:, 8:16] = 2.0**-130
    embedding.weight.data.copy_(table)
    ids = torch.randint(0, VOCAB, (n,), generator=gen, device=DEV, dtype=torch.int32)
    ids[n - s.get("rejected", 0) :] = -1
    if s.get("past"):
        ids[0] = VOCAB
    if s.get("mix"):
        pre = torch.rand(n, HC, generator=gen, device=DEV) + 0.05
    else:
        pre = torch.zeros(n, HC, device=DEV)
        pre[:, 0] = 1.0
    w = (1 + 0.1 * torch.randn(D, generator=gen, device=DEV)).bfloat16()
    return embedding, ids, pre, w


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize(
    "cell", hc_embed_collapse_norm.CELLS, ids=[c.why[:44] for c in hc_embed_collapse_norm.CELLS]
)
@torch.inference_mode()
def test_cells(cell, certifying):  # noqa: F811
    certifying(hc_embed_collapse_norm)
    embedding, ids, pre, w = _inputs(cell)
    res, h = hc_embed_collapse_norm(ids, embedding.weight, pre, w, NORM_EPS)
    ref_res, ref_h = hc_embed_collapse_norm.reference(ids, embedding.weight, pre, w, NORM_EPS)
    assert res.shape == (ids.shape[0], HC, D) and h.shape == (ids.shape[0], D)
    assert torch.equal(_bits(res), _bits(ref_res))
    assert_within_ulp(h, ref_h, element_ulp=2.0, rms_ulp=0.3)
    # the three launches the step ran before: the masked lookup, the stack and the collapse-only boundary
    stacked = token_embedding(embedding, ids).unsqueeze(1).repeat(1, HC, 1)
    old_res, old_h = hc_post_collapse_norm(None, stacked, None, None, pre, w, NORM_EPS)
    assert torch.equal(_bits(res), _bits(old_res))
    assert torch.equal(_bits(h), _bits(old_h))
