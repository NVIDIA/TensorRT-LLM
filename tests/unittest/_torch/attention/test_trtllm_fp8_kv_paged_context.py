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
"""TRTLLM context attention with paged context FMHA over an FP8 KV cache and BF16 output, on SM89.

This is the context path of a model that computes in BF16 and keeps an FP8 KV cache, with block
reuse or chunked prefill on. On SM89 it runs FMHA v2 kernels that are compiled from source for the
wheel (FP8 input, BF16 output); FP8-output kernels come from prebuilt cubins.

Each case runs a context step over fresh sequences on an FP8 cache and, as a control, on a BF16
cache, and compares both outputs with a float64 reference over the values the cache holds after the
step. Q, K and V are E4M3 numbers times the KV scale, so the FP8 path stores and reads them exactly
and the largest rounding left in the kernel is P to E4M3 before P @ V. The KV scale is not 1 so
that both descales are checked. An output of zeros has a relative error of 1 and fails.
"""

import math

import pytest
import torch

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionRuntimeFeatures,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 89,
    reason="covers the SM89 FMHA v2 FP8-input BF16-output context kernels",
)

KV_SCALE = 2.0**-2
# The paged-KV context FMHA v2 kernels are generated for 32-token pages.
PAGE = 32
# Error relative to the output norm: FP8 rounds P to E4M3 for P @ V, the BF16 control only rounds
# the output.
MAX_REL_ERR_FP8 = 6e-2
MAX_REL_ERR_BF16 = 1e-2


def _inputs(num_heads, num_kv_heads, head_dim, seq_lens, seed):
    """Q, K and V of every token, all E4M3 numbers times KV_SCALE."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def values(*shape):
        x = torch.randn(*shape, generator=gen, device="cuda") * 4
        return x.to(torch.float8_e4m3fn).float() * KV_SCALE

    num_tokens = sum(seq_lens)
    q = values(num_tokens, num_heads, head_dim)
    k = values(num_tokens, num_kv_heads, head_dim)
    v = values(num_tokens, num_kv_heads, head_dim)
    return q, k, v


def _cached_kv(manager, seq_lens, fp8):
    """Dequantized cache contents per sequence, ``[2, seq_len, num_kv_heads, head_dim]``."""
    buf = manager.get_buffers(0, kv_layout="HND")
    blocks = manager.get_batch_cache_indices(list(range(len(seq_lens))), 0)
    result = []
    for i, length in enumerate(seq_lens):
        ids = torch.tensor(blocks[i][: math.ceil(length / PAGE)], device="cuda")
        pages = buf[ids].permute(1, 0, 3, 2, 4)  # [2, n, page, kv_heads, head_dim]
        kv = pages.reshape(2, -1, *pages.shape[3:])[:, :length]
        result.append(kv.double() * (KV_SCALE if fp8 else 1.0))
    return result


def _reference(q, cached_kv, seq_lens):
    """Float64 causal self-attention of each sequence over its cache."""
    num_heads, head_dim = q.shape[1], q.shape[2]
    outputs = []
    start = 0
    for (k, v), seq_len in zip(cached_kv, seq_lens, strict=True):
        group = num_heads // k.shape[1]
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        qi = q[start : start + seq_len].double()
        start += seq_len
        scores = torch.einsum("qhd,khd->hqk", qi, k) / math.sqrt(head_dim)
        pos = torch.arange(seq_len, device="cuda")
        scores = scores.masked_fill(pos[None, None, :] > pos[None, :, None], -math.inf)
        out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)
        outputs.append(out.reshape(seq_len, num_heads * head_dim))
    return torch.cat(outputs)


def _context_step(kv_dtype, num_heads, num_kv_heads, head_dim, seq_lens, inputs):
    """One context step with paged context FMHA; returns (output, reference, cache contents)."""
    q, k, v = inputs
    fp8 = kv_dtype == DataType.FP8
    num_seqs = len(seq_lens)
    request_ids = list(range(num_seqs))
    pages = math.ceil(max(seq_lens) / PAGE)

    attn = create_attention(
        "TRTLLM",
        layer_idx=0,
        num_heads=num_heads,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8) if fp8 else None,
    )
    if fp8:
        attn.kv_cache_scaling_factor.fill_(KV_SCALE)
        attn.kv_scale_quant_orig = attn.kv_cache_scaling_factor
        attn.kv_scale_orig_quant = 1.0 / attn.kv_cache_scaling_factor

    manager = KVCacheManagerV2(
        KvCacheConfig(max_tokens=num_seqs * pages * PAGE),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=PAGE,
        max_seq_len=pages * PAGE,
        max_batch_size=num_seqs,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=kv_dtype,
    )
    try:
        manager.add_dummy_requests(request_ids, seq_lens)
        manager.get_buffers(0, kv_layout="HND").zero_()

        metadata = TrtllmAttentionMetadata(
            num_contexts=num_seqs,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0] * num_seqs),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int),
            max_num_requests=num_seqs,
            max_num_tokens=sum(seq_lens),
            kv_cache_manager=manager,
            request_ids=request_ids,
            prompt_lens=seq_lens,
            # Chunked prefill selects paged context FMHA, as block reuse does when serving.
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
        )
        metadata.prepare()
        assert metadata.use_paged_context_fmha

        num_tokens = sum(seq_lens)
        qkv = torch.cat(
            [q.reshape(num_tokens, -1), k.reshape(num_tokens, -1), v.reshape(num_tokens, -1)],
            dim=-1,
        ).to(torch.bfloat16)
        forward_args = AttentionForwardArgs(attention_mask=PredefinedAttentionMask.CAUSAL)
        out = attn.forward(qkv, None, None, metadata, forward_args=forward_args)
        output = (out[0] if isinstance(out, tuple) else out).clone()
        torch.cuda.synchronize()
        cache = _cached_kv(manager, seq_lens, fp8)
        return output, _reference(q, cache, seq_lens), cache
    finally:
        manager.shutdown()


def _rel_err(output, ref):
    return ((output.double() - ref).norm() / ref.norm()).item()


@pytest.mark.parametrize(
    "num_heads,num_kv_heads,head_dim,seq_lens",
    [
        (32, 8, 128, [24]),
        (32, 8, 128, [300, 77]),
        (32, 8, 128, [1, 32, 1024]),
        (16, 4, 192, [300, 77]),
    ],
    ids=["h32kv8d128-short", "h32kv8d128-batch2", "h32kv8d128-mixed", "h16kv4d192-batch2"],
)
def test_fp8_kv_paged_context_matches_reference(num_heads, num_kv_heads, head_dim, seq_lens):
    inputs = _inputs(num_heads, num_kv_heads, head_dim, seq_lens, seed=0)
    args = (num_heads, num_kv_heads, head_dim, seq_lens, inputs)
    out_fp8, ref_fp8, cache_fp8 = _context_step(DataType.FP8, *args)
    out_bf16, ref_bf16, cache_bf16 = _context_step(DataType.BF16, *args)

    # Both caches hold exactly the input K/V.
    _, k, v = inputs
    start = 0
    for kv_fp8, kv_bf16, seq_len in zip(cache_fp8, cache_bf16, seq_lens, strict=True):
        tokens = slice(start, start + seq_len)
        start += seq_len
        expected = torch.stack([k[tokens], v[tokens]]).double()
        assert torch.equal(kv_fp8, expected)
        assert torch.equal(kv_bf16, expected)

    assert torch.isfinite(out_fp8.float()).all()
    assert _rel_err(out_bf16, ref_bf16) < MAX_REL_ERR_BF16
    assert _rel_err(out_fp8, ref_fp8) < MAX_REL_ERR_FP8
