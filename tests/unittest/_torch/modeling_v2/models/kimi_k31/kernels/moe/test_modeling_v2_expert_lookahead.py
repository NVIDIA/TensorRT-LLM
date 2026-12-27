# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (
    route_weight_lookahead as hints,
)


@pytest.mark.cpu_only
def test_disabled_projection_uses_no_history():
    weight = torch.empty((3072, 7168), device="meta", dtype=torch.bfloat16)
    experts = SimpleNamespace(
        fc1_weight=torch.empty(0, device="meta"), fc2_weight=torch.empty(0, device="meta")
    )
    assert hints.prepare_history(experts, weight, None) is None
    assert hints.prepare_history(experts, None, None) is None


@pytest.mark.cpu_only
def test_refit_and_length_binding(monkeypatch):
    proj = torch.empty(4, 8, dtype=torch.bfloat16)
    up = torch.empty(16, dtype=torch.uint8)
    down = torch.empty(16, dtype=torch.uint8)
    original = proj.detach()
    previous_down = down.detach()
    record = hints.ExpertWeightHistory(proj, up, down)
    monkeypatch.setitem(hints._proj_histories, proj.data_ptr(), record)
    monkeypatch.setitem(hints._fc2_histories, down.data_ptr(), record)
    assert hints.projection_history(original.T) is None
    assert hints.fc2_history(previous_down) is None
    record.kv_lengths = torch.ones(1, dtype=torch.int32)
    assert hints.projection_history(original.T) is record
    assert hints.fc2_history(previous_down) is record
    proj.set_(torch.empty_like(proj))
    down.set_(torch.empty_like(down))
    assert hints.projection_history(original.T) is None
    assert hints.fc2_history(previous_down) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@torch.no_grad()
@pytest.mark.parametrize("long_kda_capture", [False, True])
def test_fp4_weight_hints_preserve_bf16_projection_across_graph_replays(
    monkeypatch, long_kda_capture
):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("the eight-row weight prefetch serves SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.splitk_chunked import (
        run_chunked_splitk,
    )

    generator = torch.Generator(device="cuda").manual_seed(1703)
    x = torch.randn((8, 7168), device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn((3072, 7168), device="cuda", dtype=torch.bfloat16, generator=generator)
    result = torch.empty((8, 3072), device="cuda", dtype=torch.bfloat16)

    def project():
        run_chunked_splitk(x, weight.T, result, True, (128, 8, 4, 6))

    project()
    expected = torch.empty_like(result)
    run_chunked_splitk(x, weight.T, expected, False, (128, 8, 4, 6))
    assert torch.equal(result, expected)
    # Only these four expert IDs can be selected in this fixture.
    up = torch.zeros((4, 768, 1792), dtype=torch.uint8, device="cuda")
    record = hints.ExpertWeightHistory(weight, up, up)
    monkeypatch.setitem(hints._proj_histories, weight.data_ptr(), record)
    record.long_kda_capture = long_kda_capture
    record.kv_lengths = torch.tensor([26374], device="cuda", dtype=torch.int32)
    record.entries[:4].copy_(
        torch.tensor([9215, 5118, 4093, 2044], device="cuda", dtype=torch.int32)
    )
    project()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project()
    for length in (524288, 524289, 206085, 600000):
        # The plain kernel uses the same FP32 partition, with no PDL
        # or weight hints. Vary the live activations on every graph replay.
        x.normal_(generator=generator)
        run_chunked_splitk(x, weight.T, expected, False, (128, 8, 4, 6))
        result.fill_(float("nan"))
        record.kv_lengths.fill_(length)
        graph.replay()
        assert torch.equal(result, expected)


@pytest.mark.cpu_only
def test_single_vector_graph_leaves_full_verify_headroom(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_key_shard as ks

    manager = SimpleNamespace(
        tokens_per_block=64, max_seq_len=1048576, max_blocks_per_seq=16388, use_fp4=False
    )
    mapping = SimpleNamespace(tp_size=16, tp_rank=0, enable_attention_dp=False, cp_size=1)
    for f in (
        "key_shard_kv_variant_enabled",
        "key_shard_oneshot_enabled",
        "key_shard_epilogue_push_enabled",
    ):
        monkeypatch.setattr(ks, f, lambda: True)
    monkeypatch.setattr(ks, "key_shard_oneshot_ordered", lambda: False)
    base = ks.resolve_key_shard_graph_variant(
        kv_cache_manager=manager, mapping=mapping, sm_count_fn=lambda: 152
    )
    ctr = ks.resolve_key_shard_graph_variant(
        kv_cache_manager=manager,
        mapping=mapping,
        sm_count_fn=lambda: 152,
        separate_full_index_band=True,
    )
    assert ctr is not None and base is not None
    assert ctr.values(1, 7) == (0, 1, 5, 3, 4)
    assert base.values(1, 7) == (0, 1, 2, 3)
    assert ctr.values(2, 7) == base.values(2, 7)
    assert [ctr.of_step(1, 7, [n]) for n in (262136, 262137, 500000, 524280, 524281, 600000)] == [
        3,
        4,
        4,
        4,
        1,
        1,
    ]
    assert ks._replayable_key_shard_variant(4, [1, 2, 3]) == 1
