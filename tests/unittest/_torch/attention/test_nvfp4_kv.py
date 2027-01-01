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

import ast
from pathlib import Path

import pytest
import torch
from utils.util import getSMVersion


@pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103, 107),
    reason="PrimsTS attention kernels require SM100, SM103, or SM107",
)
@pytest.mark.timeout(300)
def test_prims_ts_nvfp4_decode_raw_buffer_refill() -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        BatchSparseMLADecodePagedTSWrapper,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode.kernel.device import (
        nvfp4_kv,
    )

    release = next(
        node
        for node in ast.parse(Path(nvfp4_kv.__file__).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "release_raw_record"
    )
    calls = [
        ast.unparse(statement.value.func)
        for statement in release.body
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
    ]
    assert calls == [
        "cute.arch.fence_view_async_shared",
        "cute.arch.sync_warp",
    ]

    heads, length = 16, 512
    generator = torch.Generator(device="cuda").manual_seed(1729)
    codes = torch.randint(16, (length, 512), device="cuda", dtype=torch.uint8, generator=generator)
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    # Keep logits well-conditioned because the kernel rounds softmax probabilities to E4M3.
    scales = torch.tensor([0.03125, 0.0625, 0.125, 0.25], device="cuda")[
        torch.randint(4, (length, 32), device="cuda", generator=generator)
    ].to(torch.float8_e4m3fn)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    cache = torch.cat((packed, scales.view(torch.uint8)), dim=1)
    decoded = values[codes.long()] * scales.float().repeat_interleave(16, dim=1)
    query = torch.randn(1, 1, heads, 512, device="cuda", generator=generator).to(
        torch.float8_e4m3fn
    )
    indices = torch.randperm(length, device="cuda", generator=generator).to(torch.int32)[None]
    lengths = torch.full((1,), length, device="cuda", dtype=torch.int32)
    output = torch.empty(1, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    scale = 512**-0.5

    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        device=query.device,
        batch_size=1,
        num_qo_heads=heads,
        max_topk=length,
        q_dtype=query.dtype,
        kv_cache_format="nvfp4",
        softmax_scale=scale,
    )
    state = wrapper.state
    assert state is not None
    cfg = state["compile_spec"].kernel.make_config()
    assert cfg.async_nvfp4_kv_gather
    assert cfg.single_raw_prefetch
    assert cfg.raw_record_stages == 1
    assert state["requested_splits"] == 2

    logical_cache = decoded[indices[0].long()]
    scores = (query[0, 0].float() @ logical_cache.T) * scale
    expected = (scores.softmax(-1) @ logical_cache).view(1, 1, heads, 512)
    assert torch.isfinite(expected).all()
    for _ in range(8):
        output.fill_(float("nan"))
        actual = wrapper.run(query, cache, indices, lengths, out=output)
        assert actual.data_ptr() == output.data_ptr()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
