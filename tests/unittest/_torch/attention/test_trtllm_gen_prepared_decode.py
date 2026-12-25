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
"""Check prepared decode inputs before native dispatch."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha import trtllm_gen_prepared_decode as prepared

pytestmark = pytest.mark.cpu_only


def test_fp8_scale_helpers_reject_cpu_tensors() -> None:
    scale = torch.tensor(1.0, device="cpu")
    with pytest.raises(ValueError, match="bmm1_scale"):
        prepared._fp8_bmm1_scale_tensor(scale, device_index=0)
    with pytest.raises(ValueError, match="bmm2_scale"):
        prepared._fp8_bmm2_scale_tensor(scale, device_index=0)


@pytest.mark.parametrize("mla", [False, True], ids=["gqa", "mla"])
def test_decode_rejects_incompatible_kv_cache(mla: bool) -> None:
    head_dim = 576 if mla else 128
    query = torch.empty((1, 8, head_dim), dtype=torch.bfloat16)
    cache_shape = (1, 1, 32, head_dim) if mla else (1, 2, 1, 32, head_dim)
    cache = torch.empty(cache_shape, dtype=query.dtype)
    workspace = torch.empty(0, dtype=torch.uint8)
    tables = torch.zeros((1, 1), dtype=torch.int32)
    lengths = torch.ones(1, dtype=torch.int32)

    def decode(pool: torch.Tensor) -> None:
        if mla:
            prepared.trtllm_gen_mla_decode(
                query, pool, workspace, 128, 512, 64, tables, lengths, 32
            )
        else:
            prepared.trtllm_gen_gqa_decode(
                query, pool, workspace, tables, lengths, 32, bmm1_scale=1.0
            )

    with pytest.raises(ValueError, match="KV cache.*head dimension"):
        decode(cache[..., : head_dim // 2].contiguous())
    with pytest.raises(ValueError, match="KV cache.*dtype"):
        decode(cache.float())
    with pytest.raises(ValueError, match="KV cache.*device"):
        decode(cache.to("meta"))


@pytest.mark.parametrize(
    "shape,device",
    [((1, 1), "cpu"), ((2, 2, 1), "cpu"), ((1, 1, 1), "cpu"), ((1, 2, 1), "meta")],
    ids=["rank", "batch", "missing_value_pages", "device"],
)
def test_gqa_rejects_invalid_separate_page_table(shape: tuple[int, ...], device: str) -> None:
    with pytest.raises(ValueError, match="GQA page table"):
        prepared.trtllm_gen_gqa_decode(
            query=torch.empty((1, 8, 128), dtype=torch.bfloat16),
            kv_cache=torch.empty((1, 2, 1, 32, 128), dtype=torch.bfloat16),
            workspace_buffer=torch.empty(0, dtype=torch.uint8),
            block_tables=torch.zeros(shape, dtype=torch.int32, device=device),
            seq_lens=torch.ones(1, dtype=torch.int32),
            max_seq_len=32,
            bmm1_scale=1.0,
            uses_shared_paged_kv_idx=False,
        )
