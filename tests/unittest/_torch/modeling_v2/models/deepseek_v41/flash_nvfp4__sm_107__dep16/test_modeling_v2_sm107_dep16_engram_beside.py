# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four ranks: the SM107 dep16 Engram layer's lookup projection beside the caller equals the one on its stream,
bitwise."""

import importlib
import pickle
import sys
import traceback
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.engram_hash import _next_prime
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_adp_exchange import (  # noqa: E501
    engram_adp_exchange_create,
    engram_adp_exchange_hashes,
    engram_adp_push,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_table.table import (
    ShardedFp8MultiHeadEmbedding,
)
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 4
        or torch.cuda.get_device_capability() != (10, 7),
        reason="needs 4 SM107 GPUs",
    ),
]

WORLD, CAPACITY, BLOCK, HC, HIDDEN, HEAD_DIM = 4, 256, 32, 4, 5120, 256
# 255 rows per rank (51 requests x 5) and an uneven step
COUNTS = ((255, 255, 255, 255), (255, 8, 37, 200))


def _cfg():
    cfg = SimpleNamespace(
        hc_mult=HC, hidden_size=HIDDEN, engram_head_dim=HEAD_DIM, rms_norm_eps=1e-6,
        engram_max_ngram_size=3, engram_n_heads=12, engram_vocab_size=1000, engram_layer_ids=[1, 14],
    )  # fmt: skip
    seen, flat = set(), []
    for _ in cfg.engram_layer_ids:  # `engram_buckets`' prime sequence
        sizes = []
        for _ in range(cfg.engram_max_ngram_size - 1):
            cur = cfg.engram_vocab_size - 1
            for _ in range(cfg.engram_n_heads):
                cur = _next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
        flat.append(sizes)
    cfg.engram_num_embeddings = [sum(sizes) for sizes in flat]
    return cfg, flat


def _engram(cfg, mapping, layer, buckets, rank):
    """`_Engram` with the state `load` builds, from seeded rows."""
    modeling = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__dep16.modeling"
    )
    e = modeling._Engram(cfg, mapping, layer).cuda()
    gen = torch.Generator(device="cpu").manual_seed(100 + layer)
    rows = sum(buckets)
    table = torch.randn(rows, HEAD_DIM, generator=gen).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 131, (rows, HEAD_DIM // BLOCK), generator=gen, dtype=torch.uint8)
    e.table = ShardedFp8MultiHeadEmbedding(
        list_of_N=buckets, D=HEAD_DIM, block_size=BLOCK, dtype=torch.bfloat16,
        tp_size=WORLD, tp_rank=rank,
    )  # fmt: skip
    e.table.to("cuda")
    e.table.load_weights({"weight": table, "scale": scale.view(torch.float8_e8m0fnu)})
    n, k = (HC + 1) * HIDDEN, e.cols * HEAD_DIM
    e.wkv = (torch.randn(n, k, generator=gen) * 0.05).to(torch.float8_e4m3fn).cuda()
    block_scale = torch.randint(
        118, 126, (n // BLOCK, k // BLOCK), generator=gen, dtype=torch.uint8
    )
    e.wkv_s = mxfp8_row_scales(block_scale.cuda(), (n, k))
    e.wkv_sw = mxfp8_swizzled_scales(e.wkv_s)
    e.wkv_alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    e.q_weight.data.copy_(1 + 0.1 * torch.randn(HC, HIDDEN, generator=gen))
    e.k_weight.data.copy_(1 + 0.1 * torch.randn(HC, HIDDEN, generator=gen))
    e.gate_w = (e.q_weight.float() * e.k_weight.float()).contiguous()
    return e


def _same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _rank_body(counts):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=rank, enable_attention_dp=True)
        cfg, flat = _cfg()
        engrams = [_engram(cfg, mapping, layer, flat[layer], rank) for layer in range(2)]
        e0 = engrams[0]
        exchange = engram_adp_exchange_create(
            mapping, 0, WORLD, CAPACITY, e0.cols, HEAD_DIM, len(engrams)
        )
        assert exchange is not None, "no peer memory between the four GPUs"
        stream = torch.cuda.Stream()
        for e in engrams:
            e.exchange, e.push_event, e.stream = exchange, torch.cuda.Event(), stream
        n = counts[rank]
        hashes = [torch.zeros(n, e0.cols, dtype=torch.int64, device="cuda") for _ in engrams]
        x = torch.zeros(n, HC, HIDDEN, dtype=torch.bfloat16, device="cuda")

        def fill(salt):
            gen = torch.Generator(device="cpu").manual_seed(1000 * salt + rank)
            for h, buckets in zip(hashes, flat):
                h.copy_(torch.stack([torch.randint(0, b, (n,), generator=gen) for b in buckets], 1))
            x.copy_(torch.randn(n, HC, HIDDEN, generator=gen))

        def step(beside):
            # As `ModelingV2Core._engram_exchange_launch`: the hashes on this stream, the pushes on the engram stream.
            round_ = engram_adp_exchange_hashes(exchange, hashes, list(counts))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for e in engrams:
                    engram_adp_push(exchange, round_, e.hash_index, e.table)
                    e.push_event.record()
            outs = []
            for e in engrams:
                projected = e.project_beside(list(counts), round_) if beside else None
                outs.append(e(x, None, list(counts), round_, projected=projected))
            return outs

        def check(salt):
            fill(salt)
            want = step(False)
            got = step(True)
            torch.cuda.synchronize()
            for layer, (w, g) in enumerate(zip(want, got)):
                assert g.shape == (n, HC, HIDDEN) and _same(g, w), f"layer {layer}, salt {salt}"

        for salt in range(2):
            check(salt)

        # CUDA graph of the beside path, replayed on new hashes and rows against the inline path.
        fill(2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step(True)
        for salt in range(3, 6):
            fill(salt)
            graph.replay()
            want = step(False)
            torch.cuda.synchronize()
            for layer, (w, g) in enumerate(zip(want, captured)):
                assert _same(g, w), f"graph, layer {layer}, salt {salt}"
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.parametrize("counts", COUNTS, ids=["255_rows", "uneven"])
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_projection_beside_the_stream_gives_the_inline_rows(mpi_pool_executor, counts):
    assert mpi_pool_executor.num_workers == WORLD
    results = mpi_pool_executor.map(_rank_body, *zip(*[(counts,)] * WORLD))
    for r in results:
        assert r is True
