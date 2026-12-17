# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``KdaLayer.partial`` on a generation-only verify step through the gated verify (the gates' up projections in the
verify kernel, ``kda_mtp_decode_gated``) against the layer's unfused form (the batched GEMM of the gates, then
``kda_mtp_decode``): bit for bit the same partial, recurrent state, conv windows and replay caches, over three
layers of one step, eager and replayed from a CUDA graph.

The weights are random at the layer's shapes; the hybrid-cache metadata and the cache manager are stand-ins with
the fields the layer reads.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers import (  # noqa: E501
    kda as kda_layer,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.gemm.low_m_bf16_gemm import (  # noqa: E501
    gb300_gemms,
)

pytestmark = pytest.mark.skipif(
    not gb300_gemms(), reason="the layer takes the gated verify on GB300's one-GEMM projection"
)

#: GLM-5.3-Flash's KDA at TP4: 16 of 64 heads, K = V = 128, conv width 4; the model's hidden size.
HEADS, HEAD_DIM, HIDDEN = 16, 128, 4096
DIM = HEADS * HEAD_DIM
GATE_ROWS = -(-(2 * HEAD_DIM + HEADS) // 8) * 8
LOWER_BOUND, EPS = -5.0, 1e-5
MUTABLE = (
    "temporal",
    "kda_conv_q",
    "kda_conv_k",
    "kda_conv_v",
    "kda_k_cache",
    "kda_g_cache",
    "kda_v_cache",
    "kda_beta_cache",
)


def _layer(gen: torch.Generator, index: int) -> kda_layer.KdaLayer:
    def rnd(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)

    proj = torch.zeros((3 * DIM + GATE_ROWS, HIDDEN), dtype=torch.bfloat16, device="cuda")
    proj[: 3 * DIM + 2 * HEAD_DIM + HEADS] = rnd(
        3 * DIM + 2 * HEAD_DIM + HEADS, HIDDEN, scale=HIDDEN**-0.5
    )
    fb_gb = rnd(2 * DIM, HEAD_DIM, scale=HEAD_DIM**-0.5)
    conv = rnd(3 * DIM, 4, scale=0.3)
    o_norm = 1 + rnd(HEAD_DIM, scale=0.1)
    weights = kda_layer.KdaWeights(
        proj=proj,
        qkv=proj[: 3 * DIM],
        fa_ga_b=proj[3 * DIM :],
        fb_gb=fb_gb,
        fb_gb_t=fb_gb.view(2, DIM, HEAD_DIM).transpose(1, 2),
        o_proj=rnd(HIDDEN, DIM, scale=DIM**-0.5),
        a_log=torch.empty(HEADS, device="cuda").uniform_(1, 16, generator=gen).log(),
        dt_bias=torch.empty(DIM, device="cuda").uniform_(
            math.log(1e-3), math.log(1e-1), generator=gen
        ),
        o_norm=o_norm,
        o_norm_f32=o_norm.float(),
        conv=conv,
        conv_t=tuple(t.t().contiguous() for t in conv.split(DIM)),
        conv_f32=tuple(t.float().contiguous() for t in conv.split(DIM)),
        conv_bias=torch.zeros(DIM, dtype=torch.bfloat16, device="cuda"),
    )
    dims = SimpleNamespace(
        kda_heads_local=HEADS,
        kda_head_dim=HEAD_DIM,
        kda_channels_local=DIM,
        kda_gate_lower_bound=LOWER_BOUND,
        rms_eps=EPS,
    )
    return kda_layer.KdaLayer(weights, dims, index, aux=None)


def _cache(gen: torch.Generator, pool: int, num_spec: int) -> SimpleNamespace:
    """One layer's pools with what a previous round would have left."""

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    keys = rnd(pool, num_spec, HEADS, HEAD_DIM)
    return SimpleNamespace(
        has_kda_replay_caches=True,
        temporal=(rnd(pool, HEADS, HEAD_DIM, HEAD_DIM) * 0.05).float(),
        kda_conv_q=(rnd(pool, 3 + num_spec, DIM) * 0.5).bfloat16().transpose(1, 2),
        kda_conv_k=(rnd(pool, 3 + num_spec, DIM) * 0.5).bfloat16().transpose(1, 2),
        kda_conv_v=(rnd(pool, 3 + num_spec, DIM) * 0.5).bfloat16().transpose(1, 2),
        kda_k_cache=(keys / keys.norm(dim=-1, keepdim=True))
        .reshape(pool, num_spec, DIM)
        .bfloat16(),
        kda_g_cache=(LOWER_BOUND * torch.sigmoid(rnd(pool, num_spec, DIM))).float(),
        kda_v_cache=torch.nn.functional.silu(rnd(pool, num_spec, DIM)).bfloat16(),
        kda_beta_cache=torch.sigmoid(rnd(pool, num_spec, HEADS)).bfloat16(),
        prev_num_accepted_tokens=torch.zeros(pool, dtype=torch.int32, device="cuda"),
    )


def _step(batch: int, num_spec: int, seed: int):
    """``(layers, caches, step, metadata, x)``: three layers of one verify step and their stand-in metadata."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pool = batch + 3
    layers = [_layer(gen, i) for i in range(3)]
    caches = [_cache(gen, pool, num_spec) for _ in layers]
    slots = torch.randperm(pool, generator=gen, device="cuda")[:batch].to(torch.int32)
    replay = torch.randperm(pool, generator=gen, device="cuda")[:batch].to(torch.int32)
    for cache in caches:
        cache.prev_num_accepted_tokens[replay.long()] = torch.tensor(
            [(n + seed) % (num_spec + 1) for n in range(batch)], dtype=torch.int32, device="cuda"
        )
    rows = batch * (1 + num_spec)
    step = SimpleNamespace(
        num_ctx_tokens=0,
        num_contexts=0,
        num_generations=batch,
        num_generation_tokens=rows,
        gen_tokens_per_request=1 + num_spec,
    )
    by_layer = {layer.layer_idx: cache for layer, cache in zip(layers, caches)}
    metadata = SimpleNamespace(
        mamba_metadata=SimpleNamespace(
            state_indices=slots,
            replay_state_indices=replay,
            generation_state_indices=None,
            generation_replay_state_indices=None,
        ),
        kv_cache_manager=SimpleNamespace(mamba_layer_cache=lambda idx: by_layer[idx]),
    )
    x = (torch.randn(rows, HIDDEN, generator=gen, device="cuda") * 0.5).bfloat16()
    return layers, caches, step, metadata, x


def _forward(layers, step, metadata, x) -> list[torch.Tensor]:
    outs = []
    for layer in layers:
        x = layer.partial(x, step, metadata)
        outs.append(x)
    return outs


@pytest.mark.parametrize("batch, num_spec", [(1, 3), (3, 3), (8, 3), (5, 2)])
def test_gated_verify_step_matches_the_unfused_layer(batch, num_spec, monkeypatch) -> None:
    """The layer's partial and every pool it updates equal the unfused form's bit for bit, eager and from a CUDA
    graph."""
    assert batch <= kda_layer._GATED_VERIFY_MAX_REQUESTS
    seed = 7 * batch + num_spec
    layers, caches, step, metadata, x = _step(batch, num_spec, seed)
    fresh = [[getattr(c, f).clone() for f in MUTABLE] for c in caches]

    def restore():
        for cache, saved in zip(caches, fresh):
            for name, t in zip(MUTABLE, saved):
                getattr(cache, name).copy_(t)

    def pools():
        return [getattr(c, f).clone() for c in caches for f in MUTABLE]

    with monkeypatch.context() as patch:
        patch.setattr(kda_layer, "_GATED_VERIFY_MAX_REQUESTS", 0)
        want = _forward(layers, step, metadata, x)
        torch.cuda.synchronize()
    want_pools = pools()
    restore()
    got = _forward(layers, step, metadata, x)
    torch.cuda.synchronize()
    for g, w in zip(got, want):
        assert torch.equal(g, w), "the partial differs from the unfused layer's"
    for g, w in zip(pools(), want_pools):
        assert torch.equal(g, w), "a pool differs from the unfused layer's"
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _forward(layers, step, metadata, x)
    restore()
    graph.replay()
    torch.cuda.synchronize()
    for g, w in zip(captured, want):
        assert torch.equal(g, w), "the replayed partial differs from the unfused layer's"
    for g, w in zip(pools(), want_pools):
        assert torch.equal(g, w), "a replayed pool update differs from the unfused layer's"
