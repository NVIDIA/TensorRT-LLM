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
@pytest.mark.timeout(300)
def test_prims_ts_mla_decode_multiwarp_correction() -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        BatchSparseMLADecodePagedTSWrapper,
    )

    heads, length = 32, 512
    generator = torch.Generator(device="cuda").manual_seed(1730)
    codes = torch.randint(16, (length, 512), device="cuda", dtype=torch.uint8, generator=generator)
    codes[:, 0] = (torch.arange(length, device="cuda") // 128 + 2).to(torch.uint8)
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0], device="cuda")[
        torch.randint(4, (length, 32), device="cuda", generator=generator)
    ].to(torch.float8_e4m3fn)
    scales[:, 0] = 1.0
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    rope = torch.randn(length, 64, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    scale_blocks = torch.arange(32, device="cuda")
    scale_offsets = 8 * (scale_blocks % 4) + scale_blocks // 4
    cache = torch.empty(length, 352, device="cuda", dtype=torch.uint8)
    cache[:, :256] = packed
    cache[:, 256:320] = rope.view(torch.uint8)
    cache[:, 320 + scale_offsets] = scales.view(torch.uint8)
    decoded = values[codes.long()] * scales.float().repeat_interleave(16, dim=1)
    decoded = torch.cat((decoded, rope.float()), dim=1)
    query = torch.randn(1, 1, heads, 576, device="cuda", generator=generator) * 0.01
    query[..., 0] = torch.linspace(4, 8, heads, device="cuda")
    query = query.to(torch.float8_e4m3fn)
    indices = torch.arange(length, device="cuda", dtype=torch.int32).view(1, length)
    lengths = torch.full((1,), length, device="cuda", dtype=torch.int32)
    output = torch.empty(1, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    scale = 576**-0.5

    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        device=query.device,
        batch_size=1,
        num_qo_heads=heads,
        max_topk=length,
        q_dtype=query.dtype,
        qk_rope_head_dim=64,
        kv_cache_format="nvfp4.fp8rope",
        softmax_scale=scale,
    )
    state = wrapper.state
    assert state is not None
    cfg = state["compile_spec"].kernel.make_config()
    assert cfg.tile_size_q == 64
    assert cfg.softmax_num_warps > 1
    assert cfg.correction_num_warps > 1
    assert cfg.ws_pv
    assert state["requested_splits"] == 2

    scores = (query[0, 0].float() @ decoded.T) * scale
    expected = (scores.softmax(-1) @ decoded[:, :512]).view(1, 1, heads, 512)
    assert torch.isfinite(expected).all()
    output.fill_(float("nan"))
    actual = wrapper.run(query, cache, indices, lengths, out=output)
    assert actual.data_ptr() == output.data_ptr()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
