# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of MlaLayer.generation_partial: a CUDA graph capture (with its aux stream) gives the eager
result bit for bit, and so does the selection on ``kpool_select`` instead of ``kpool_select_decode``."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.checkpoint import (  # noqa: E501
    dequantize_block_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers import (  # noqa: E501
    mla as mla_module,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.mla import (  # noqa: E501
    MlaHeads,
    MlaLayer,
    MlaWeights,
    SparseAttentionScratch,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.streams import (  # noqa: E501
    AuxStream,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.kpool_select import (  # noqa: E501
    kpool_select,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.schedule import (  # noqa: E501
    StepSchedule,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 target runs on sm_100 and sm_103",
)

DEV = torch.device("cuda")
TPB, PAGES = 32, 300
DIMS = SimpleNamespace(
    hidden=1024,
    q_lora=1536,
    kv_lora=512,
    mla_heads=64,
    mla_heads_local=16,
    tp_size=4,
    qk_nope=256,
    v_head=256,
    index_heads=32,
    index_head_dim=128,
    index_kpool=4,
    index_topk=2048,
    select_k=512,
    index_always_select_tail=True,
    rms_eps=1e-5,
    max_num_tokens=512,
)


def _fp8(g, n, k):
    w = (torch.randn(n, k, generator=g, device=DEV) * 2).to(torch.float8_e4m3fn)
    return w, torch.full((n // 128, k // 128), 0.01, device=DEV)


def _weights(g) -> MlaWeights:
    d, bf = DIMS, torch.bfloat16
    qkv_a, qkv_a_scale = _fp8(g, d.q_lora + d.kv_lora, d.hidden)
    q_b, q_b_scale = _fp8(g, d.mla_heads_local * d.qk_nope, d.q_lora)
    o, o_scale = _fp8(g, d.hidden, d.mla_heads_local * d.v_head)
    heads = MlaHeads(
        q_b=q_b,
        q_b_scale=q_b_scale,
        w_k=(torch.randn(16, d.qk_nope, d.kv_lora, generator=g, device=DEV) * 0.05).to(bf),
        w_v_t=(torch.randn(16, d.kv_lora, d.v_head, generator=g, device=DEV) * 0.05).to(bf),
        o=o,
        o_scale=o_scale,
    )

    def vec(n, scale, base=0.0):
        return (base + scale * torch.randn(n, generator=g, device=DEV)).to(bf)

    # Both input GEMMs' BF16 weights as one, as load_mla lays them out; the two are its row views.
    inputs_bf16 = torch.cat(
        [
            dequantize_block_fp8(qkv_a, qkv_a_scale),
            (torch.randn(288, d.hidden, generator=g, device=DEV) * 0.04).to(bf),
        ]
    )
    split = d.q_lora + d.kv_lora
    return MlaWeights(
        qkv_a=qkv_a,
        qkv_a_scale=qkv_a_scale,
        inputs_bf16=inputs_bf16,
        qkv_a_bf16=inputs_bf16[:split],
        q_norm=vec(d.q_lora, 0.1, 1.0),
        kv_norm=vec(d.kv_lora, 0.1, 1.0),
        index_kgw=inputs_bf16[split:],
        index_q=(torch.randn(4096, d.q_lora, generator=g, device=DEV) * 0.03).to(bf),
        index_k_norm=vec(128, 0.1, 1.0),
        index_k_bias=vec(128, 0.1),
        index_ape=(0.5 * torch.randn(4, 128, generator=g, device=DEV)).to(bf),
        local=heads,
        full=heads,
        q_b_bf16=dequantize_block_fp8(q_b, q_b_scale),
        o_bf16=dequantize_block_fp8(o, o_scale),
    )


def _layer(requests: int, tokens: int, ctx: int, seed: int):
    """An MLA layer, its step schedule over ``requests`` generation requests of ``tokens`` rows at about
    ``ctx`` cached tokens (randomly filled caches) and the step's input rows."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    used = -(-(ctx + 8) // TPB)
    slots = requests * used + 4
    tables = torch.zeros(requests, PAGES, dtype=torch.int64, device=DEV)
    tables[:, :used] = torch.randperm(slots, generator=g, device=DEV)[: requests * used].view(
        requests, used
    )
    latent = torch.randn(slots, TPB, 1, 512, generator=g, device=DEV).to(torch.float8_e4m3fn)
    index = torch.randn(slots, TPB, 1, 384, generator=g, device=DEV).to(torch.bfloat16)
    manager = SimpleNamespace(
        tokens_per_block=TPB,
        get_latent_state_buffer=lambda layer: latent,
        get_index_state_buffer=lambda layer: index,
    )
    kv = (ctx + torch.arange(requests, device=DEV) % 4).to(torch.int32)
    step = StepSchedule(
        num_contexts=0,
        num_ctx_tokens=0,
        num_generations=requests,
        gen_tokens_per_request=tokens,
        ctx_cu_seqlens=[0],
        cached_lens=[],
        kv_lens=kv,
        block_tables=tables,
        metadata=SimpleNamespace(kv_cache_manager=manager),
    )
    layer = MlaLayer(_weights(g), DIMS, 0, AuxStream(), SparseAttentionScratch(DIMS))
    x = torch.randn(requests * tokens, DIMS.hidden, generator=g, device=DEV).to(torch.bfloat16)
    return layer, step, x, (latent, index)


@pytest.mark.parametrize(
    "requests, tokens, ctx", [(2, 4, 3000), (3, 4, 9000), (4, 1, 6000), (1, 4, 1000)]
)
def test_generation_partial_graph_and_selection(requests, tokens, ctx, monkeypatch):
    """Eager, captured and the ``kpool_select`` selection give the same output and caches bit for bit."""
    layer, step, x, caches = _layer(
        requests, tokens, ctx, seed=requests * 1000 + tokens * 100 + ctx
    )
    eager = layer.generation_partial(x, step).clone()
    torch.cuda.synchronize()
    snapshot = [c.view(torch.uint8).clone() for c in caches]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = layer.generation_partial(x, step)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)
    for cache, before in zip(caches, snapshot):
        assert torch.equal(cache.view(torch.uint8), before)

    def triton_select(scores, visible, tables, tpb, **kwargs):
        return kpool_select(scores, visible, tables, tpb, **kwargs)

    monkeypatch.setattr(mla_module, "kpool_select_decode", triton_select)
    assert torch.equal(layer.generation_partial(x, step), eager)
    graph.reset()
