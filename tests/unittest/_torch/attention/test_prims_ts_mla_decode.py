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

import pytest
import torch
from utils.util import getSMVersion


@pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103, 107),
    reason="PrimsTS attention kernels require SM100, SM103, or SM107",
)
def test_fp8_decode_reuses_softmax_groups() -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
    )

    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    batch = sm_count + 1
    heads, length, page_size = 256, 384, 32
    pages_per_request = length // page_size
    generator = torch.Generator(device="cuda").manual_seed(1729)
    query = torch.randn(batch, 1, heads, 576, device="cuda", generator=generator).to(
        torch.float8_e4m3fn
    )
    cache = torch.randn(
        batch * pages_per_request,
        page_size,
        576,
        device="cuda",
        generator=generator,
    ).to(torch.float8_e4m3fn)
    assert query.dtype == torch.float8_e4m3fn
    assert cache.dtype == torch.float8_e4m3fn
    block_tables = torch.arange(
        batch * pages_per_request, device="cuda", dtype=torch.int32
    ).reshape(batch, pages_per_request)
    lengths = torch.full((batch,), length, device="cuda", dtype=torch.int32)
    output = torch.empty(batch, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    scale = 576**-0.5

    wrapper = BatchMLADecodePagedTSWrapper()
    wrapper.plan(
        device=query.device,
        batch_size=batch,
        num_qo_heads=heads,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=page_size,
        max_kv_len=length,
        max_q_len=1,
        packed_query=False,
        q_dtype=query.dtype,
        kv_dtype=cache.dtype,
        out_dtype=output.dtype,
        softmax_scale=scale,
    )
    state = wrapper.plan_state
    assert state is not None
    policy = dict(state.policy)
    assert policy["kernel"] == "throughput_2cta"
    assert policy["num_ctas_per_head_dim"] == 2
    assert policy["use_persistent_scheduler"]
    assert not policy["use_clc_dynamic_persistent_scheduler"]
    assert state.split_kv == 1
    assert batch * (heads // 128) > sm_count

    # Use the actual quantized operands, not their pre-quantization values.
    logical_cache = cache.float().reshape(batch, length, 576)
    scores = torch.bmm(query[:, 0].float(), logical_cache.transpose(1, 2)) * scale
    expected = torch.bmm(scores.softmax(dim=-1), logical_cache[..., :512]).unsqueeze(1)
    assert expected.dtype == torch.float32
    assert torch.isfinite(expected).all()

    for _ in range(8):
        output.fill_(float("nan"))
        actual = wrapper.run(
            query,
            cache,
            block_tables,
            lengths,
            out=output,
        )
        assert isinstance(actual, torch.Tensor)
        assert actual.data_ptr() == output.data_ptr()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103, 107),
    reason="PrimsTS attention kernels require SM100, SM103, or SM107",
)
def test_fp8_latency_1cta_causal_decode_varying_seqlens() -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        BatchMLADecodePagedTSWrapper,
    )

    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    batch = max(sm_count * 2, 512)
    heads, page_size, max_pages = 32, 32, 8
    max_kv_len = 4096
    generator = torch.Generator(device="cuda").manual_seed(2026)
    query = (torch.randn(batch, 1, heads, 576, device="cuda", generator=generator) * 0.5).to(
        torch.float8_e4m3fn
    )
    cache = (
        torch.randn(batch * max_pages, page_size, 576, device="cuda", generator=generator) * 0.5
    ).to(torch.float8_e4m3fn)
    table_cols = max_kv_len // page_size
    block_tables = torch.zeros((batch, table_cols), device="cuda", dtype=torch.int32)
    block_tables[:, :max_pages] = torch.arange(
        batch * max_pages, device="cuda", dtype=torch.int32
    ).reshape(batch, max_pages)
    # Vary KV lengths across persistent waves so per-tile task-cache updates
    # (seq_len_kv, kv_visible_end, local_kv_tiles) are exercised every tile.
    lengths = torch.empty(batch, device="cuda", dtype=torch.int32)
    lengths[0::3] = 33
    lengths[1::3] = 150
    lengths[2::3] = 251
    output = torch.empty(batch, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    scale = 576**-0.5

    wrapper = BatchMLADecodePagedTSWrapper()
    wrapper.plan(
        device=query.device,
        batch_size=batch,
        num_qo_heads=heads,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=page_size,
        max_kv_len=max_kv_len,
        max_q_len=1,
        packed_query=False,
        q_dtype=query.dtype,
        kv_dtype=cache.dtype,
        out_dtype=output.dtype,
        mask_type="causal",
        softmax_scale=scale,
        zero_empty_rows=False,
    )
    state = wrapper.plan_state
    assert state is not None
    policy = dict(state.policy)
    assert policy["kernel"] == "throughput_latency_1cta"
    assert policy["use_persistent_scheduler"]
    assert state.split_kv == 1
    assert batch > sm_count

    output.fill_(float("nan"))
    actual = wrapper.run(
        query,
        cache,
        block_tables,
        lengths,
        out=output,
    )
    assert isinstance(actual, torch.Tensor)
    assert actual.data_ptr() == output.data_ptr()
    assert torch.isfinite(actual).all()

    # Check rows from both the first and final persistent waves.
    check_rows = list(range(24)) + list(range(batch - 24, batch))
    for row in check_rows:
        kv_len = int(lengths[row].item())
        num_pages = (kv_len + page_size - 1) // page_size
        kv = cache[block_tables[row, :num_pages]].reshape(-1, 576)[:kv_len].float()
        scores = torch.matmul(query[row, 0].float(), kv.transpose(0, 1)) * scale
        expected = torch.matmul(scores.softmax(dim=-1), kv[:, :512])
        torch.testing.assert_close(actual[row, 0].float(), expected, atol=2e-2, rtol=2e-2)
