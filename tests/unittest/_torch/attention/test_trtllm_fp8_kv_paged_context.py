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

Each case runs a context step with an FP8 cache and, as a control, with a BF16 cache. Each output is
compared with a float64 reference over the values its cache holds after the step. The step processes
either whole fresh sequences or a chunk after a cached prefix, as in block reuse and chunked
prefill. Q, K and V are E4M3 numbers times the KV scale, so the FP8 path stores and reads them
exactly and the largest rounding left in the kernel is P to E4M3 before P @ V. The KV scale is not 1
so that both descales are checked. An output of zeros has a relative error of 1 and fails. Errors
are checked per sequence so that a longer sequence cannot hide a short chunk's error.
"""

import json
import math

import pytest
import torch
from kv_cache_utils import fill_kv_cache_logical

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionRuntimeFeatures,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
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
# This is the default ``tokens_per_block``. FMHA v2 takes the page size at runtime.
PAGE = 32
# Error relative to the output norm: FP8 rounds P to E4M3 for P @ V, the BF16 control only rounds
# the output.
MAX_REL_ERR_FP8 = 6e-2
MAX_REL_ERR_BF16 = 1e-2


def _inputs(num_heads, num_kv_heads, head_dim, cached, q_lens, seed):
    """Query, cached K/V and new K/V, all E4M3 numbers times KV_SCALE."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def values(*shape):
        x = torch.randn(*shape, generator=gen, device="cuda") * 4
        return x.to(torch.float8_e4m3fn).float() * KV_SCALE

    num_tokens = sum(q_lens)
    q = values(num_tokens, num_heads, head_dim)
    new_k = values(num_tokens, num_kv_heads, head_dim)
    new_v = values(num_tokens, num_kv_heads, head_dim)
    cached_k = [values(c, num_kv_heads, head_dim) for c in cached]
    cached_v = [values(c, num_kv_heads, head_dim) for c in cached]
    return q, cached_k, cached_v, new_k, new_v


def _cached_kv(manager, total, fp8):
    """Dequantized cache contents per sequence, ``[2, total_len, num_kv_heads, head_dim]``."""
    buf = manager.get_buffers(0, kv_layout="HND")
    blocks = manager.get_batch_cache_indices(list(range(len(total))), 0)
    result = []
    for i, length in enumerate(total):
        ids = torch.tensor(blocks[i][: math.ceil(length / PAGE)], device="cuda")
        pages = buf[ids].permute(1, 0, 3, 2, 4)  # [2, n, page, kv_heads, head_dim]
        kv = pages.reshape(2, -1, *pages.shape[3:])[:, :length]
        result.append(kv.double() * (KV_SCALE if fp8 else 1.0))
    return result


def _reference(q, cached_kv, cached, q_lens):
    """Float64 causal attention of each sequence's new tokens over its whole cache, per sequence."""
    num_heads, head_dim = q.shape[1], q.shape[2]
    outputs = []
    for qi, (k, v), c, q_len in zip(q.split(q_lens), cached_kv, cached, q_lens, strict=True):
        group = num_heads // k.shape[1]
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qi.double(), k) / math.sqrt(head_dim)
        key_pos = torch.arange(k.shape[0], device=q.device)
        last_key = c + torch.arange(q_len, device=q.device)
        scores = scores.masked_fill(key_pos[None, None, :] > last_key[None, :, None], -math.inf)
        out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)
        outputs.append(out.reshape(q_len, num_heads * head_dim))
    return outputs


def _context_step(kv_dtype, num_heads, num_kv_heads, head_dim, cached, q_lens, inputs, tmp_path):
    """One context step with paged context FMHA over a cache that holds the prefixes.

    Returns the output and the reference per sequence, the cache contents after the step, and the
    names of the CUDA kernels that ran.
    """
    q, cached_k, cached_v, new_k, new_v = inputs
    fp8 = kv_dtype == DataType.FP8
    num_seqs = len(q_lens)
    request_ids = list(range(num_seqs))
    total = [c + n for c, n in zip(cached, q_lens, strict=True)]
    pages = math.ceil(max(total) / PAGE)

    attn = create_attention(
        "TRTLLM",
        layer_idx=0,
        num_heads=num_heads,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8) if fp8 else None,
    )
    assert isinstance(attn, TrtllmAttention)
    if fp8:
        attn.kv_cache_scaling_factor.fill_(KV_SCALE)
        attn.attn_layer_config.kv_scale_quant_orig = attn.kv_cache_scaling_factor
        attn.attn_layer_config.kv_scale_orig_quant = 1.0 / attn.kv_cache_scaling_factor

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
        manager.add_dummy_requests(request_ids, total)
        manager.get_buffers(0, kv_layout="HND").zero_()
        # The pool stores K/V divided by the KV scale. The helper only casts.
        pool_scale = KV_SCALE if fp8 else 1.0
        fill_kv_cache_logical(
            manager,
            0,
            request_ids,
            [k / pool_scale for k in cached_k],
            [v / pool_scale for v in cached_v],
            kv_layout="HND",
        )

        metadata = TrtllmAttentionMetadata(
            num_contexts=num_seqs,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached),
            seq_lens=torch.tensor(q_lens, dtype=torch.int),
            max_num_requests=num_seqs,
            max_num_tokens=sum(q_lens),
            kv_cache_manager=manager,
            request_ids=request_ids,
            # For a context row, this is the token count of the chunk, excluding the cached prefix.
            prompt_lens=q_lens,
            # Chunked prefill selects paged context FMHA, as block reuse does when serving.
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
        )
        metadata.prepare()
        assert metadata.use_paged_context_fmha

        num_tokens = sum(q_lens)
        qkv = torch.cat(
            [
                q.reshape(num_tokens, -1),
                new_k.reshape(num_tokens, -1),
                new_v.reshape(num_tokens, -1),
            ],
            dim=-1,
        ).to(torch.bfloat16)
        forward_args = AttentionForwardArgs(attention_mask=PredefinedAttentionMask.CAUSAL)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            out = attn.forward(qkv, None, None, metadata, forward_args=forward_args)
            output = (out[0] if isinstance(out, tuple) else out).clone()
            torch.cuda.synchronize()
        trace = tmp_path / f"{kv_dtype.name}.json"
        prof.export_chrome_trace(str(trace))
        kernels = {
            event["name"]
            for event in json.loads(trace.read_text())["traceEvents"]
            if event.get("cat") == "kernel"
        }
        cache = _cached_kv(manager, total, fp8)
        return output.split(q_lens), _reference(q, cache, cached, q_lens), cache, kernels
    finally:
        manager.shutdown()


def _rel_errs(outputs, refs):
    """Error of each sequence relative to the norm of its reference."""
    return [
        ((out.double() - ref).norm() / ref.norm()).item()
        for out, ref in zip(outputs, refs, strict=True)
    ]


@pytest.mark.parametrize(
    "num_heads,num_kv_heads,head_dim,cached,q_lens",
    [
        (32, 8, 128, [0], [24]),
        (32, 8, 128, [0, 0], [300, 77]),
        (32, 8, 128, [0, 0, 0], [1, 32, 1024]),
        (16, 4, 192, [0, 0], [300, 77]),
        # Most chunks are shorter than the 64-token Q tile. One is 100 tokens long. The cases cover
        # short and long prefixes, both aligned and unaligned. An off-by-one causal offset shows up
        # most clearly after a short prefix.
        (32, 8, 128, [97], [63]),
        (32, 8, 128, [961], [63]),
        (32, 8, 128, [1216, 64, 40], [4, 4, 100]),
        (16, 4, 192, [97], [63]),
    ],
    ids=[
        "h32kv8d128-short",
        "h32kv8d128-batch2",
        "h32kv8d128-mixed",
        "h16kv4d192-batch2",
        "h32kv8d128-cached97",
        "h32kv8d128-cached961",
        "h32kv8d128-cached-mixed",
        "h16kv4d192-cached97",
    ],
)
def test_fp8_kv_paged_context_matches_reference(
    tmp_path, num_heads, num_kv_heads, head_dim, cached, q_lens
):
    inputs = _inputs(num_heads, num_kv_heads, head_dim, cached, q_lens, seed=0)
    args = (num_heads, num_kv_heads, head_dim, cached, q_lens, inputs, tmp_path)
    out_fp8, ref_fp8, cache_fp8, kernels_fp8 = _context_step(DataType.FP8, *args)
    out_bf16, ref_bf16, cache_bf16, _ = _context_step(DataType.BF16, *args)

    # The FP8-input BF16-output FMHA v2 kernel ran for the FP8 step.
    assert any(
        f"q_paged_kv_{head_dim}" in name and "output_bf16_sm89" in name for name in kernels_fp8
    ), kernels_fp8

    # Both caches hold exactly the prefix followed by the new K/V.
    _, cached_k, cached_v, new_k, new_v = inputs
    new_kv = zip(new_k.split(q_lens), new_v.split(q_lens), strict=True)
    for i, (k, v) in enumerate(new_kv):
        expected = torch.stack([torch.cat([cached_k[i], k]), torch.cat([cached_v[i], v])]).double()
        assert torch.equal(cache_fp8[i], expected)
        assert torch.equal(cache_bf16[i], expected)

    assert all(torch.isfinite(out.float()).all() for out in out_fp8)
    errs_bf16 = _rel_errs(out_bf16, ref_bf16)
    errs_fp8 = _rel_errs(out_fp8, ref_fp8)
    assert all(err < MAX_REL_ERR_BF16 for err in errs_bf16), errs_bf16
    assert all(err < MAX_REL_ERR_FP8 for err in errs_fp8), errs_fp8
