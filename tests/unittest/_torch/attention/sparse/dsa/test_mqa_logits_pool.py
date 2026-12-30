# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The eager MQA-logits allocator pools: the values computed in the bounded pool are those of the default allocator."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture
def clean_pools():
    indexer._MQA_BOUNDED_POOLS.clear()
    yield
    indexer._MQA_BOUNDED_POOLS.clear()
    torch.cuda.empty_cache()


def test_bounded_pool_values_match_the_default_allocator(clean_pools):
    dev = torch.device("cuda", torch.cuda.current_device())
    q = torch.randn(300, 64, device=dev)
    k = torch.randn(9000, 64, device=dev)
    want = q @ k.t()
    got = indexer._run_mqa_logits(dev, 9000, lambda: q @ k.t(), 300)
    assert torch.equal(got, want)
