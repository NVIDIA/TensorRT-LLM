# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeCo over the VisualGen block-causal rollout cache."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import DeCoAttention
from tensorrt_llm._torch.visual_gen.cache import PagedRolloutKVCache, RolloutSpec


def test_paged_deco_support(require_deco_kernels, deco_recipe):
    require_deco_kernels()
    kwargs = dict(num_heads=4, num_kv_heads=2, quant_attention_config=deco_recipe())
    layer = DeCoAttention(**kwargs, dtype=torch.bfloat16)
    assert layer.support_kv_cache()
    for page_size in (8, 16, 32, 64, 128):
        assert layer.support_kv_cache_page_size(page_size)
        assert not layer.support_kv_cache_page_size(page_size, torch.float16)
    for page_size in (4, 24, 256):
        assert not layer.support_kv_cache_page_size(page_size)
    assert not DeCoAttention(**kwargs, head_dim=64).support_kv_cache()
    assert not DeCoAttention(**kwargs, dtype=torch.float16).support_kv_cache()


@pytest.fixture
def rollout(require_deco_kernels, deco_recipe):
    device = require_deco_kernels()
    layer = DeCoAttention(
        num_heads=4,
        num_kv_heads=2,
        dtype=torch.bfloat16,
        quant_attention_config=deco_recipe(),
    )
    spec = RolloutSpec(
        window_tokens=26, max_staged_tokens=26, causal_blocks={13: 2}, max_pin_tokens=17
    )
    cache = PagedRolloutKVCache(
        num_layers=1,
        num_kv_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        tokens_per_page=8,
        device=device,
        pool_tokens=PagedRolloutKVCache.pool_tokens_for(spec, tokens_per_page=8),
    )
    try:
        cache.open(spec, pin_tokens=17)
        yield layer, cache
    finally:
        cache.shutdown()


def test_paged_deco_inputs(rollout):
    """The direct paged API also validates the metadata before launching a kernel."""
    layer, cache = rollout
    pool = cache.kv_buffer(0)
    tables = cache.tables(cache.plan(26, 13))
    q = pool.new_zeros((2, 13, 4, 128))
    with pytest.raises(ValueError, match="kv_pool"):
        layer.forward_paged_kv(q, pool[:, :, :1].contiguous(), tables)
    with pytest.raises(NotImplementedError, match="BF16"):
        layer.forward_paged_kv(q.half(), pool, tables)
    with pytest.raises(ValueError, match="page_table"):
        layer.forward_paged_kv(q, pool, tables._replace(page_table=tables.page_table[0]))
    with pytest.raises(ValueError, match="seq_lens_kv"):
        layer.forward_paged_kv(q, pool, tables._replace(seq_lens_kv=tables.seq_lens_kv[:1]))
    with pytest.raises(ValueError, match="page_table"):
        layer.forward_paged_kv(q, pool, tables._replace(page_table=tables.page_table[:, ::2]))


def test_paged_deco_replay(rollout):
    """Two short clean blocks share partial pages. The second replay advances the window."""
    layer, cache = rollout
    device = cache.kv_buffer(0).device
    # Identical keys yield uniform weights. Opposite signs distinguish the two KV heads.
    keys = torch.full((17, 2, 128), 0.01, device=device, dtype=torch.bfloat16)
    values = torch.full_like(keys, 4)
    values[:, 1].neg_()
    cache.write_range(0, 0, keys, values)
    cache.commit(17)
    plan = cache.plan(26, 13)
    fused = torch.full((1, 27, 8, 128), 0.01, device=device, dtype=keys.dtype)
    q, k, v = fused.split((4, 2, 2), dim=2)
    assert q.stride(1) == 8 * 128
    v.fill_(1)
    v[:, :, 1].neg_()
    v[:, 13:].neg_()
    fused[:, 26:].fill_(float("nan"))
    with pytest.raises(NotImplementedError, match="full attention"):
        layer.forward(q, k, v, kv=plan, attention_mask=PredefinedAttentionMask.CAUSAL)
    with pytest.raises(NotImplementedError, match="key_padding_mask"):
        layer.forward(q, k, v, kv=plan, key_padding_mask=torch.ones_like(k[:, :, 0, 0]))
    with pytest.raises(NotImplementedError, match="token_tags"):
        layer.forward(q, k, v, kv=plan, kv_token_tags=torch.zeros(27, device=device))

    def check(out, means):
        assert out.shape == q.shape
        for block, mean in enumerate(means):
            rows = out[:, block * 13 : (block + 1) * 13]
            expected = torch.full_like(rows, mean)
            expected[:, :, 2:].neg_()
            torch.testing.assert_close(rows, expected, atol=0, rtol=0.05)
        assert torch.count_nonzero(out[:, 26:]) == 0

    layer.forward(q, k, v, kv=plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer.forward(q, k, v, kv=plan)
    graph.replay()
    assert cache.tables(plan).seq_lens_kv.tolist() == [30, 43]
    check(out, (81 / 30, 68 / 43))
    cache.commit(26)
    graph.replay()
    # Both blocks now see the pinned prefix, 26 preceding tokens and their own 13.
    assert cache.tables(plan).seq_lens_kv.tolist() == [56, 56]
    check(out, (81 / 56, 55 / 56))

    # Nonuniform scores make misreading the Q stride observable as well.
    fused[:, :26].normal_(generator=torch.Generator(device=device).manual_seed(11))
    graph.replay()
    dense = layer.forward(q.contiguous(), k.contiguous(), v.contiguous(), kv=plan)
    assert torch.equal(out, dense)
