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
    DG_SCHEDULE_BLOCK_KV,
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
    hist_topk_logits_width,
    hist_topk_supported,
    iss_l_thresh,
    paged_mqa_logits_metadata,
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
    assert hist_topk_logits_width(32776, 8) == 32896
    assert hist_topk_logits_width(32776, 4) == 32896
    assert hist_topk_logits_width(32768, 8) == 32768
    assert hist_topk_logits_width(9000, 4) == 9088
    assert hist_topk_logits_width(1_048_584, 8) == MAX_SHARD
    assert hist_topk_logits_width(1_048_584, 4) == MAX_SHARD_W4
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


_LOCAL_BYPASS_CELLS = tuple(c for c in cute_hist_topk.CELLS if c.spec["group_size"] == 1)
_DISTRIBUTED_ISS_CELLS = tuple(c for c in cute_hist_topk.CELLS if c.spec["group_size"] > 1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", paged_mqa_logits_metadata.CELLS, ids=lambda c: c.why)
def test_paged_mqa_logits_metadata_cells_reference_cpu(cell) -> None:
    """Validate ``PagedMqaLogitsMetadata.CELLS`` invariants, reference, and guards on CPU."""
    spec = cell.spec
    shard_lens = torch.tensor(spec["shard_lens"], dtype=torch.int32).view(-1, 1)
    num_sms = 152
    out = torch.empty((num_sms + 1, 2), dtype=torch.int32)
    paged_mqa_logits_metadata.is_valid(shard_lens, spec["block_kv"], num_sms, out)
    ref = paged_mqa_logits_metadata.reference(shard_lens, spec["block_kv"], num_sms, out)
    assert ref.shape == (num_sms + 1, 2) and ref.dtype == torch.int32
    # Start at (0, 0), end at (num_reqs, 0), monotonically non-decreasing in (req, split).
    assert tuple(ref[0].tolist()) == (0, 0)
    assert tuple(ref[-1].tolist()) == (shard_lens.shape[0], 0)
    for sm in range(num_sms):
        assert tuple(ref[sm].tolist()) <= tuple(ref[sm + 1].tolist())

    with pytest.raises(ValueError, match="non-empty 2-D int32"):
        paged_mqa_logits_metadata.is_valid(shard_lens.view(-1), spec["block_kv"], num_sms, out)
    with pytest.raises(ValueError, match="out must be int32"):
        paged_mqa_logits_metadata.is_valid(
            shard_lens, spec["block_kv"], num_sms, torch.empty((num_sms + 1, 2), dtype=torch.int64)
        )


@pytest.mark.cpu_only
def test_paged_mqa_logits_metadata_uneven_shard_composition_cpu() -> None:
    """Compose ``cute_hist_shard_meta`` + ``paged_mqa_logits_metadata`` across uneven TP8 ranks."""
    kv_lens = torch.tensor([32768, 131072, 355000, 575000], dtype=torch.int32)
    tpb = 32
    max_pages = (575000 + tpb - 1) // tpb
    bt = torch.arange(len(kv_lens) * max_pages, dtype=torch.int32).view(len(kv_lens), max_pages)
    cap = max_shard_for_world(8)
    num_sms = 152
    schedules = []
    for rank in (0, 3, 7):
        shard_ctx = torch.empty(len(kv_lens), dtype=torch.int32)
        shard_bt = torch.empty((len(kv_lens), cap // tpb), dtype=torch.int32)
        ref_ctx, _ = cute_hist_shard_meta.reference(
            kv_lens, bt, shard_ctx, shard_bt, 8, rank, tpb, ISS_DEFAULT_L_THRESH
        )
        out = torch.empty((num_sms + 1, 2), dtype=torch.int32)
        sched = paged_mqa_logits_metadata.reference(
            ref_ctx.view(-1, 1), DG_SCHEDULE_BLOCK_KV, num_sms, out
        )
        assert tuple(sched[0].tolist()) == (0, 0)
        assert tuple(sched[-1].tolist()) == (len(kv_lens), 0)
        schedules.append((rank, ref_ctx.tolist(), sched))
    # Last rank receives shorter uneven shards for 355K/575K than rank 0.
    assert schedules[0][1][2] > schedules[-1][1][2]


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize("cell", paged_mqa_logits_metadata.CELLS, ids=lambda c: c.why)
def test_paged_mqa_logits_metadata_cells_gpu(cell) -> None:
    """Every ``PagedMqaLogitsMetadata.CELLS`` entry matches its plain-PyTorch reference on GPU."""
    spec = cell.spec
    dev = torch.device("cuda")
    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    shard_lens = torch.tensor(spec["shard_lens"], dtype=torch.int32, device=dev).view(-1, 1)
    out = torch.full((num_sms + 1, 2), -1, dtype=torch.int32, device=dev)
    paged_mqa_logits_metadata.is_valid(shard_lens, spec["block_kv"], num_sms, out)
    got = paged_mqa_logits_metadata(shard_lens, spec["block_kv"], num_sms, out)
    assert got is out
    ref = paged_mqa_logits_metadata.reference(shard_lens, spec["block_kv"], num_sms, out)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize("cell", _LOCAL_BYPASS_CELLS, ids=lambda c: c.why)
def test_cute_hist_topk_local_bypass_cells(cell) -> None:
    """Exercise every local-bypass (``group_size=1``) cell directly without clamping.

    Distributed TP8 cells (``group_size=8``) run in ``test_modeling_v2_cute_hist_topk_op_matrix.py``
    over a real 8-rank MNNVL multicast workspace against the global multi-rank reference.
    """
    assert _DISTRIBUTED_ISS_CELLS, "distributed TP8 cells must remain declared on CuteHistTopk"
    spec = cell.spec
    dev = torch.device("cuda")
    next_n = spec["next_n"]
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(next_n,))
    assert all(int(v) <= BASE_MAX_SHARD for v in spec["kv_lens"])
    rows = len(spec["kv_lens"]) * next_n
    kv_lens = torch.tensor(spec["kv_lens"], dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(42 + sum(spec["kv_lens"]))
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
    ("kv_lens_list", "pattern", "logits_width"),
    [
        ([2048], "randn", MAX_SHARD),
        ([2051], "randn", MAX_SHARD),
        ([32768], "randn", MAX_SHARD),
        ([32770], "randn", hist_topk_logits_width(32776, 8)),
        ([131072], "randn", MAX_SHARD),
        ([65536], "ties", MAX_SHARD),
        ([65536], "special", MAX_SHARD),
        ([131072], "saturated", MAX_SHARD),
        ([2049, 32768, 65536, 131072], "randn", MAX_SHARD),
        ([32768, 65536, 131072, 131072], "ties", MAX_SHARD),
        ([65536, 131072, 131072, 131072], "saturated", MAX_SHARD),
        ([2048, 2051, 32768, 65536, 98304, 131072] * 2, "randn", MAX_SHARD),
        ([2048, 4096, 32768, 65536, 98304, 110000, 131072, 131072] * 2, "ties", MAX_SHARD),
    ],
)
def test_cute_hist_topk_local_bypass_exactness(
    kv_lens_list: list[int], pattern: str, logits_width: int
) -> None:
    dev = torch.device("cuda")
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(4,))
    next_n = 4
    num_seqs = len(kv_lens_list)
    rows = num_seqs * next_n
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=dev)

    g = torch.Generator(device=dev)
    g.manual_seed(1234 + sum(kv_lens_list))
    logits = torch.randn((rows, logits_width), dtype=torch.float32, device=dev, generator=g)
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
        out.fill_(-1)
        graph.replay()
        eager = torch.full_like(out, -1)
        cute_hist_topk(logits, kv_lens, eager, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
        assert torch.equal(canonical_rows(out), canonical_rows(eager))
        ref = cute_hist_topk.reference(
            [logits], kv_lens, out, next_n=next_n, group_size=1, l_thresh=ISS_DEFAULT_L_THRESH
        )
        torch.testing.assert_close(canonical_rows(out), ref)


@pytest.mark.cpu_only
def test_cute_hist_topk_launchers_clean_up_on_popen_failure_and_interrupt(monkeypatch) -> None:
    """Verify worker cleanup on partial Popen failure and MPI job cleanup on KeyboardInterrupt."""
    import importlib.util
    import signal
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    here = Path(__file__).resolve().parent

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    matrix = _load("_cute_hist_topk_op_matrix_cpu", here / "_cute_hist_topk_op_matrix.py")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    events: list[tuple] = []

    def _failing_popen(*_a, **_k):
        if events:
            raise OSError("boom")
        events.append(("spawn", 3001))
        return SimpleNamespace(
            pid=3001, wait=lambda timeout=None: events.append(("wait", 3001)) or 0
        )

    monkeypatch.setattr(matrix.subprocess, "Popen", _failing_popen)
    monkeypatch.setattr(matrix.os, "killpg", lambda pid, sig: events.append(("killpg", pid, sig)))
    with pytest.raises(OSError, match="boom"):
        matrix._spawn_ranks()
    assert events == [("spawn", 3001), ("killpg", 3001, signal.SIGKILL), ("wait", 3001)]

    monkeypatch.syspath_prepend(str(here.parents[3] / "comm"))
    entry = _load(
        "_test_cute_hist_topk_matrix_cpu", here / "test_modeling_v2_cute_hist_topk_op_matrix.py"
    )
    monkeypatch.setattr(entry, "_sm103_devices", lambda: 4)
    monkeypatch.setenv(entry._LAUNCH_ENV, "mpirun -n 8")
    mpi_events: list[tuple] = []

    def _wait(timeout=None):
        mpi_events.append(("wait", timeout))
        if timeout == 60:
            raise subprocess.TimeoutExpired("mpi", timeout)
        if timeout is not None:
            raise KeyboardInterrupt()
        return 0

    monkeypatch.setattr(
        entry.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=4004, wait=_wait)
    )
    monkeypatch.setattr(
        entry.os, "killpg", lambda pid, sig: mpi_events.append(("killpg", pid, sig))
    )
    with pytest.raises(KeyboardInterrupt):
        entry.test_cute_hist_topk_tp8_op_matrix()
    assert mpi_events[1:] == [
        ("killpg", 4004, signal.SIGTERM),
        ("wait", 60),
        ("killpg", 4004, signal.SIGKILL),
        ("wait", None),
    ]
