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
"""``SkipSoftmaxParams.uses_spcompress`` selects the 2:4 activation-sparsity context FMHA kernels."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.sparse.skip_softmax.params import SkipSoftmaxParams
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_NUM_TOKENS = 512
_NUM_HEADS = 2
# The kernel library has 2:4 kernels for paged KV with this page size only.
_TOKENS_PER_BLOCK = 32


def _context_forward(head_dim: int, uses_spcompress: bool) -> tuple[torch.Tensor, set[str]]:
    """Runs one FP8 paged-context prefill. Returns the output and the names of the GPU kernels."""
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    attn = TrtllmAttention(
        layer_idx=0,
        num_heads=_NUM_HEADS,
        head_dim=head_dim,
        num_kv_heads=_NUM_HEADS,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        sparse_params=SkipSoftmaxParams(uses_spcompress=uses_spcompress),
    )
    manager = KVCacheManagerV2(
        KvCacheConfig(max_tokens=_NUM_TOKENS),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=_NUM_HEADS,
        head_dim=head_dim,
        tokens_per_block=_TOKENS_PER_BLOCK,
        max_seq_len=_NUM_TOKENS,
        max_batch_size=1,
        mapping=mapping,
        dtype=DataType.FP8,
    )
    try:
        manager.add_dummy_requests([0], [_NUM_TOKENS])
        metadata = TrtllmAttentionMetadata(
            num_contexts=1,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            seq_lens=torch.tensor([_NUM_TOKENS], dtype=torch.int),
            max_num_requests=1,
            max_num_tokens=_NUM_TOKENS,
            kv_cache_manager=manager,
            request_ids=[0],
            prompt_lens=[_NUM_TOKENS],
            mapping=mapping,
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
        )
        metadata.prepare()
        generator = torch.Generator(device="cuda").manual_seed(0)
        qkv = torch.randn(
            _NUM_TOKENS, 3 * _NUM_HEADS * head_dim, generator=generator, device="cuda"
        ).to(torch.bfloat16)
        with (
            torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof,
            torch.no_grad(),
        ):
            output = attn.forward(qkv, None, None, metadata)
            torch.cuda.synchronize()
    finally:
        manager.shutdown()
    assert isinstance(output, torch.Tensor)
    return output, {event.key for event in prof.key_averages()}


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the 2:4 activation-sparsity FMHA kernels are SM107-specific",
)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_uses_spcompress_selects_sparse_context_kernel(head_dim: int) -> None:
    dense_output, dense_kernels = _context_forward(head_dim, uses_spcompress=False)
    sparse_output, sparse_kernels = _context_forward(head_dim, uses_spcompress=True)

    assert not any("Spcomp" in name for name in dense_kernels), dense_kernels
    assert any("Spcomp" in name for name in sparse_kernels), sparse_kernels
    # The 2:4 kernels drop half of the scores, so the output cannot be the dense output.
    assert bool(sparse_output.isfinite().all())
    assert not torch.equal(sparse_output, dense_output)
