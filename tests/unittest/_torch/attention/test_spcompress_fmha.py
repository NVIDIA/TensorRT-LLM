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

import math

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionRuntimeFeatures,
    PredefinedAttentionMask,
)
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

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the 2:4 activation-sparsity FMHA kernels are SM107-specific",
)

_NUM_TOKENS = 512
_NUM_HEADS = 2
# The kernel library has 2:4 kernels for paged KV with this page size only.
_TOKENS_PER_BLOCK = 32
# Error relative to the output norm. The kernels round P to E4M3 for P @ V.
_MAX_REL_ERR = 6e-2


def _inputs(head_dim: int) -> torch.Tensor:
    """Q, K and V, ``[3, tokens, heads, head_dim]``. All values are E4M3 numbers."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (3, _NUM_TOKENS, _NUM_HEADS, head_dim)
    return torch.randn(shape, generator=generator, device="cuda").to(torch.float8_e4m3fn).float()


def _context_forward(
    qkv: torch.Tensor,
    uses_spcompress: bool,
    mask: PredefinedAttentionMask = PredefinedAttentionMask.CAUSAL,
    tokens_per_block: int = _TOKENS_PER_BLOCK,
) -> tuple[torch.Tensor, set[str]]:
    """Runs one FP8 paged-context prefill. Returns the output and the names of the GPU kernels."""
    head_dim = qkv.shape[-1]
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
        tokens_per_block=tokens_per_block,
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
        assert metadata.use_paged_context_fmha
        packed = qkv.transpose(0, 1).reshape(_NUM_TOKENS, -1).to(torch.bfloat16)
        with (
            torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof,
            torch.no_grad(),
        ):
            output = attn.forward(
                packed, None, None, metadata, forward_args=AttentionForwardArgs(attention_mask=mask)
            )
            torch.cuda.synchronize()
    finally:
        manager.shutdown()
    assert isinstance(output, torch.Tensor)
    return output, {event.key for event in prof.key_averages()}


def _reference(qkv: torch.Tensor, uses_spcompress: bool) -> torch.Tensor:
    """Float64 attention without a mask. 2:4 keeps the top two of every four scores along K."""
    q, k, v = qkv.double()
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(qkv.shape[-1])
    if uses_spcompress:
        groups = scores.unflatten(-1, (-1, 4))
        kept = torch.zeros_like(groups, dtype=torch.bool)
        kept.scatter_(-1, groups.topk(2, dim=-1).indices, True)
        scores = groups.masked_fill(~kept, -math.inf).flatten(-2)
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).reshape(_NUM_TOKENS, -1)


def _rel_err(output: torch.Tensor, reference: torch.Tensor) -> float:
    return ((output.double() - reference).norm() / reference.norm()).item()


# Each head size has its own 2:4 kernels.
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_uses_spcompress_selects_sparse_context_kernel(head_dim: int) -> None:
    qkv = _inputs(head_dim)
    dense_output, dense_kernels = _context_forward(qkv, uses_spcompress=False)
    sparse_output, sparse_kernels = _context_forward(qkv, uses_spcompress=True)

    assert not any("Spcomp" in name for name in dense_kernels), dense_kernels
    assert any("Spcomp" in name for name in sparse_kernels), sparse_kernels
    # The 2:4 kernels drop half of the scores, so the output cannot be the dense output.
    assert bool(sparse_output.isfinite().all())
    assert not torch.equal(sparse_output, dense_output)


@pytest.mark.parametrize("uses_spcompress", [False, True])
def test_context_output_matches_reference(uses_spcompress: bool) -> None:
    # Without a mask, 2:4 applies to all scores. Causal kernels keep the masked tiles dense.
    qkv = _inputs(head_dim=128)
    output, kernels = _context_forward(qkv, uses_spcompress, PredefinedAttentionMask.FULL)

    assert any("Spcomp" in name for name in kernels) == uses_spcompress, kernels
    assert _rel_err(output, _reference(qkv, uses_spcompress)) < _MAX_REL_ERR
    # The dense and 2:4 references are far apart, so the check above tells them apart.
    assert _rel_err(output, _reference(qkv, not uses_spcompress)) > 2 * _MAX_REL_ERR


def test_sparse_causal_context_ignores_future_tokens() -> None:
    qkv = _inputs(head_dim=128)
    # Not a multiple of four, so one 2:4 group has both visible and masked keys.
    num_visible = _NUM_TOKENS // 2 + 1
    changed = qkv.clone()
    changed[1:, num_visible:] = -qkv[1:, num_visible:]
    output, kernels = _context_forward(qkv, uses_spcompress=True)
    changed_output, _ = _context_forward(changed, uses_spcompress=True)

    assert any("Spcomp" in name for name in kernels), kernels
    assert torch.equal(output[:num_visible], changed_output[:num_visible])
    # The later rows do use the changed keys and values.
    assert not torch.equal(output[num_visible:], changed_output[num_visible:])


def test_error_names_uses_spcompress_without_sparse_kernel() -> None:
    with pytest.raises(RuntimeError, match="retry with uses_spcompress=False"):
        _context_forward(_inputs(head_dim=128), uses_spcompress=True, tokens_per_block=64)
