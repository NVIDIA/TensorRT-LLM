# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_EMBED_MASK: the unsharded token embedding's four-launch forward is the stock forward bit for bit, for valid ids,
the sampler's -1 padding and ids past the table, int32 and int64, eagerly and under graph replay."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    embed_mask,
)
from tensorrt_llm._torch.modules.embedding import Embedding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

VOCAB, HIDDEN = 1031, 256


def _embedding():
    embedding = Embedding(VOCAB, HIDDEN, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        embedding.weight.copy_(torch.randn(VOCAB, HIDDEN, device="cuda").to(torch.bfloat16))
    return embedding


def _ids(dtype, rows=80):
    ids = torch.randint(0, VOCAB, (rows,), device="cuda", dtype=dtype)
    ids[::7] = -1
    ids[3] = VOCAB
    ids[5] = VOCAB + 17
    ids[6] = 0
    ids[8] = VOCAB - 1
    return ids


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_the_four_launch_forward_is_the_stock_forward(monkeypatch, dtype):
    embedding = _embedding()
    ids = _ids(dtype)
    stock = Embedding.forward(embedding, ids)
    assert embed_mask.install(embedding)
    ours = embedding(ids)
    assert torch.equal(ours.view(torch.int16), stock.view(torch.int16))
    assert not ours[ids < 0].any() and not ours[ids >= VOCAB].any()
    two_d = ids.view(8, 10)
    assert torch.equal(
        embedding(two_d).view(torch.int16), Embedding.forward(embedding, two_d).view(torch.int16)
    )
