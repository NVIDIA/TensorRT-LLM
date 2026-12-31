# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime numerical tests for pure CuTe-DSL histogram-exchange ISS-4/8/16 & local bypass."""

from __future__ import annotations

import platform

import pytest
import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._hist_topk_decode_kernel import (
    BASE_MAX_SHARD,
    MAX_ROWS,
    MAX_SHARD,
    MAX_SHARD_W4,
    TOP_K,
    max_shard_for_world,
    workspace_words,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dsa.cute_hist_topk import (
    ISS_B1_L_THRESH_TP8,
    ISS_B1_L_THRESH_TP16,
    ISS_B2_L_THRESH,
    ISS_B3_L_THRESH,
    ISS_DEFAULT_L_THRESH,
    build_local_hist_topk_workspace,
    canonical_rows,
    cute_hist_shard_meta,
    cute_hist_topk,
    default_l_thresh,
    hist_topk_supported,
    iss_l_thresh,
    shard_capacity,
    should_use_iss,
)
from tensorrt_llm.mapping import Mapping


def _is_sm10x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 10


@pytest.mark.cpu_only
def test_should_use_iss_static_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    assert should_use_iss(1_048_576, 1, 4, 4, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 1, 4, 4, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 16, 64, 4, 32, has_workspace=True)
    assert should_use_iss(1_048_576, 1, 4, 8, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 16, 64, 8, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 16, 64, 16, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 17, 68, 4, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 17, 68, 8, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 1, 4, 2, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 1, 4, 8, 32, has_workspace=True, skip_gen=True)
    assert not should_use_iss(1_048_576, 1, 4, 8, 32, has_workspace=False)
    assert shard_capacity(1_048_584, 4) == MAX_SHARD_W4 == max_shard_for_world(4)
    assert shard_capacity(1_048_584, 8) == MAX_SHARD == max_shard_for_world(8)
    assert workspace_words(4, MAX_ROWS) * 4 <= 32 * 1024 * 1024
    assert default_l_thresh(4) == 32768
    assert default_l_thresh(8) == ISS_DEFAULT_L_THRESH
    assert default_l_thresh(16) == ISS_DEFAULT_L_THRESH
    assert iss_l_thresh(4, 1) == 32768
    assert iss_l_thresh(4, 4) == 32768
    assert iss_l_thresh(8, 1) == ISS_B1_L_THRESH_TP8 == 49152
    assert iss_l_thresh(8, 2) == ISS_B2_L_THRESH == 49152
    assert iss_l_thresh(8, 3) == ISS_B3_L_THRESH == 16384
    assert iss_l_thresh(8, 16) == ISS_B3_L_THRESH == 16384
    assert iss_l_thresh(16, 1) == ISS_B1_L_THRESH_TP16 == 65536
    assert iss_l_thresh(16, 2) == ISS_B2_L_THRESH == 49152
    assert iss_l_thresh(16, 4) == ISS_B3_L_THRESH == 16384

    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    assert hist_topk_supported(Mapping(world_size=4, rank=0, gpus_per_node=4, tp_size=4))
    assert hist_topk_supported(
        Mapping(world_size=4, rank=0, gpus_per_node=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)
    )
    assert hist_topk_supported(Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=8))
    assert hist_topk_supported(Mapping(world_size=16, rank=0, gpus_per_node=4, tp_size=16))
    assert not hist_topk_supported(Mapping(world_size=2, rank=0, gpus_per_node=4, tp_size=2))
    assert not hist_topk_supported(
        Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=4, pp_size=2)
    )
    assert not hist_topk_supported(
        Mapping(world_size=4, rank=0, gpus_per_node=4, tp_size=4, enable_attention_dp=True)
    )
    assert not hist_topk_supported(
        Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=4, cp_size=2)
    )
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: False))
    assert not hist_topk_supported(Mapping(world_size=4, rank=0, gpus_per_node=4, tp_size=4))
    assert not hist_topk_supported(Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=8))


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", cute_hist_shard_meta.CELLS, ids=lambda c: c.why)
def test_cute_hist_shard_meta_cells_reference_cpu(cell) -> None:
    """Validate every ``CuteHistShardMeta.CELLS`` entry against ``is_valid`` and ``reference``."""
    spec = cell.spec
    group_size = spec["group_size"]
    rank = spec["rank"]
    tpb = spec["tokens_per_block"]
    kv_lens = torch.tensor(spec["kv_lens"], dtype=torch.int32)
    max_pages = (max(spec["kv_lens"]) + tpb - 1) // tpb
    bt = torch.arange(len(kv_lens) * max_pages, dtype=torch.int32).view(len(kv_lens), max_pages)
    shard_ctx = torch.empty(len(kv_lens), dtype=torch.int32)
    cap = max_shard_for_world(group_size)
    shard_bt = torch.empty((len(kv_lens), cap // tpb), dtype=torch.int32)
    cute_hist_shard_meta.is_valid(
        kv_lens, bt, shard_ctx, shard_bt, group_size, rank, tpb, ISS_DEFAULT_L_THRESH
    )
    ref_ctx, ref_bt = cute_hist_shard_meta.reference(
        kv_lens, bt, shard_ctx, shard_bt, group_size, rank, tpb, ISS_DEFAULT_L_THRESH
    )
    assert ref_ctx.shape == shard_ctx.shape
    assert ref_bt.shape == shard_bt.shape
    assert bool((ref_ctx >= 1).all())


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize("cell", cute_hist_shard_meta.CELLS, ids=lambda c: c.why)
def test_cute_hist_shard_meta_cells_gpu(cell) -> None:
    """Run every ``CuteHistShardMeta.CELLS`` spec on GPU and check exact reference parity."""
    spec = cell.spec
    dev = torch.device("cuda")
    group_size = spec["group_size"]
    rank = spec["rank"]
    tpb = spec["tokens_per_block"]
    kv_lens = torch.tensor(spec["kv_lens"], dtype=torch.int32, device=dev)
    max_pages = (max(spec["kv_lens"]) + tpb - 1) // tpb
    bt = torch.arange(len(kv_lens) * max_pages, dtype=torch.int32, device=dev).view(
        len(kv_lens), max_pages
    )
    shard_ctx = torch.empty(len(kv_lens), dtype=torch.int32, device=dev)
    cap = max_shard_for_world(group_size)
    shard_bt = torch.empty((len(kv_lens), cap // tpb), dtype=torch.int32, device=dev)
    cute_hist_shard_meta.is_valid(
        kv_lens, bt, shard_ctx, shard_bt, group_size, rank, tpb, ISS_DEFAULT_L_THRESH
    )
    cute_hist_shard_meta(
        kv_lens, bt, shard_ctx, shard_bt, group_size, rank, tpb, ISS_DEFAULT_L_THRESH
    )
    ref_ctx, ref_bt = cute_hist_shard_meta.reference(
        kv_lens, bt, shard_ctx, shard_bt, group_size, rank, tpb, ISS_DEFAULT_L_THRESH
    )
    torch.testing.assert_close(shard_ctx, ref_ctx)
    torch.testing.assert_close(shard_bt, ref_bt)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize(
    ("group_size", "ranks", "l_thresh"),
    [
        (4, (0, 2, 3), 32768),
        (8, (0, 3, 7), 16384),
        (8, (0, 3, 7), 49152),
        (8, (0, 3, 7), ISS_DEFAULT_L_THRESH),
    ],
)
def test_cute_hist_shard_meta_bypass_and_sharded(
    group_size: int, ranks: tuple[int, ...], l_thresh: int
) -> None:
    dev = torch.device("cuda")
    kv_lens = torch.tensor(
        [16384, 16385, 32768, 49152, 49153, 65536, 131072, 355000, 575000, 1048576, 1048584],
        dtype=torch.int32,
        device=dev,
    )
    max_pages = (1048584 + 31) // 32
    bt = torch.arange(len(kv_lens) * max_pages, dtype=torch.int32, device=dev).view(
        len(kv_lens), max_pages
    )
    shard_ctx = torch.empty(len(kv_lens), dtype=torch.int32, device=dev)
    cap = max_shard_for_world(group_size)
    shard_bt = torch.empty((len(kv_lens), cap // 32), dtype=torch.int32, device=dev)

    for rank in ranks:
        cute_hist_shard_meta(kv_lens, bt, shard_ctx, shard_bt, group_size, rank, 32, l_thresh)
        ref_ctx, ref_bt = cute_hist_shard_meta.reference(
            kv_lens, bt, shard_ctx, shard_bt, group_size, rank, 32, l_thresh
        )
        torch.testing.assert_close(shard_ctx, ref_ctx)
        torch.testing.assert_close(shard_bt, ref_bt)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize("cell", cute_hist_topk.CELLS, ids=lambda c: c.why)
def test_cute_hist_topk_cells_local_bypass_and_reference(cell) -> None:
    """Exercise every ``CuteHistTopk.CELLS`` entry's batch/next_n/length shape on a single GPU.

    Multi-rank ISS cells (``kv_len > BASE_MAX_SHARD``) scale their per-rank shard width to
    ``BASE_MAX_SHARD`` so each rank's local-bypass kernel path and reference remain verified on
    single-GPU CI.
    """
    spec = cell.spec
    dev = torch.device("cuda")
    next_n = spec["next_n"]
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(next_n,))
    # Clamp each sequence length to the single-rank local-bypass limit so world=1 runs locally.
    local_kv_lens = [min(int(v), BASE_MAX_SHARD) for v in spec["kv_lens"]]
    rows = len(local_kv_lens) * next_n
    kv_lens = torch.tensor(local_kv_lens, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(42 + sum(local_kv_lens))
    logits = torch.randn((rows, MAX_SHARD), dtype=torch.float32, device=dev, generator=g)
    out = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)
    cute_hist_topk.is_valid(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
    cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
    ref = cute_hist_topk.reference(
        [logits], kv_lens, out, next_n=next_n, group_size=1, l_thresh=ISS_DEFAULT_L_THRESH
    )
    torch.testing.assert_close(canonical_rows(out), ref)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize(
    ("kv_lens_list", "pattern"),
    [
        ([2048], "randn"),
        ([2051], "randn"),
        ([32768], "randn"),
        ([131072], "randn"),
        ([65536], "ties"),
        ([65536], "special"),
        ([131072], "saturated"),
        ([2049, 32768, 65536, 131072], "randn"),
        ([32768, 65536, 131072, 131072], "ties"),
        ([65536, 131072, 131072, 131072], "saturated"),
        ([2048, 2051, 32768, 65536, 98304, 131072] * 2, "randn"),
        ([2048, 4096, 32768, 65536, 98304, 110000, 131072, 131072] * 2, "ties"),
    ],
)
def test_cute_hist_topk_local_bypass_exactness(kv_lens_list: list[int], pattern: str) -> None:
    dev = torch.device("cuda")
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(4,))
    next_n = 4
    num_seqs = len(kv_lens_list)
    rows = num_seqs * next_n
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=dev)

    g = torch.Generator(device=dev)
    g.manual_seed(1234 + sum(kv_lens_list))
    logits = torch.randn((rows, MAX_SHARD), dtype=torch.float32, device=dev, generator=g)
    if pattern == "ties":
        logits = (logits * 4.0).round() / 4.0
    elif pattern == "special":
        logits[:, 0] = float("inf")
        logits[:, 1] = float("-inf")
        logits[:, 2] = 0.0
        logits[:, 3] = -0.0
        logits[:, 4] = float("nan")
        logits[:, 5] = -float("nan")
    elif pattern == "saturated":
        logits[:, :66000] = 1.0
        logits[:, 66000:131072] = 2.0

    out = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)
    cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
    ref = cute_hist_topk.reference(
        [logits], kv_lens, out, next_n=next_n, group_size=1, l_thresh=ISS_DEFAULT_L_THRESH
    )
    torch.testing.assert_close(canonical_rows(out), ref)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
def test_cute_hist_topk_local_bypass_cuda_graph() -> None:
    dev = torch.device("cuda")
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(4,))
    num_seqs = 16
    next_n = 4
    rows = num_seqs * next_n
    kv_lens = torch.tensor([32768, 131072] * (num_seqs // 2), dtype=torch.int32, device=dev)
    logits = torch.randn((rows, MAX_SHARD), dtype=torch.float32, device=dev)
    out = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)

    cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)

    for pair in ([2048, 2051], [65536, 131072], [131072, 32768]):
        lens = pair * (num_seqs // 2)
        kv_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=dev))
        logits.normal_()
        graph.replay()
        ref = cute_hist_topk.reference(
            [logits], kv_lens, out, next_n=next_n, group_size=1, l_thresh=ISS_DEFAULT_L_THRESH
        )
        torch.testing.assert_close(canonical_rows(out), ref)
