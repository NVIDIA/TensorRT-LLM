# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank test of the hc_allreduce_post_collapse_norm entry: the fused launch against the engine's one-shot
`AllReduce` followed by `hc_post_collapse_norm`, bit for bit (the kernel's sum is the library kernel's: fp32 in
rank order, one bf16 rounding), eager and replayed from a CUDA graph, for a bf16 partial and for an unfinalized
MoE partial (exact inputs, so any finalize summation order gives the same bits).

The certified cells use four GPUs via `mpi_pool_executor`. Run the fabric checks separately
with four ranks per GB300 node in one NVLink domain. Launch this file as a Python script
with 24 MPI ranks for RSAR or eight for DKG/ObAR.
"""

import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.distributed.ops import get_allreduce_workspace
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_allreduce_post_collapse_norm import (  # noqa: E501
    hc_allreduce_post_collapse_norm,
)
from tensorrt_llm._torch.modules.mhc.mhc_lowm import LamportAllReduce, MoeUnfinalized
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = [
    pytest.mark.threadleak(enabled=False),
]

D, EPS = 5120, 1e-6


def _operands(n, seed, rank, moe):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    res = torch.randn(n, 4, D, generator=gen, device="cuda").bfloat16()
    post = 2 * torch.sigmoid(torch.randn(n, 4, generator=gen, device="cuda"))
    comb = torch.softmax(torch.randn(n, 4, 4, generator=gen, device="cuda"), -1)
    pre = torch.sigmoid(torch.randn(n, 4, generator=gen, device="cuda")) + 1e-6
    w = (1 + 0.1 * torch.randn(D, generator=gen, device="cuda")).bfloat16()
    gx = torch.Generator(device="cuda").manual_seed(seed * 100 + rank + 1)
    x = torch.randn(n, D, generator=gx, device="cuda").bfloat16()
    x[:, :16] = 0.0
    x[:, 16:32] = -0.0  # -0.0 is the Lamport "not yet written" marker
    if moe:
        rows, k = n * 6 + 7, 6
        x = torch.randint(-64, 64, (n, D), generator=gx, device="cuda").bfloat16() / 16
        fc2 = torch.randint(-128, 128, (rows, D), generator=gx, device="cuda").bfloat16() / 16
        perm = (
            torch.randperm(rows, generator=gx, device="cuda")[: n * k]
            .view(n, k)
            .to(torch.int32)
            .contiguous()
        )
        # -1: the expert of that slot is on another rank; token 0 has none here
        perm[torch.rand(n, k, generator=gx, device="cuda") < 0.25] = -1
        perm[0] = -1
        scales = 2.0 ** torch.randint(-2, 2, (n, k), generator=gx, device="cuda").float()
        x = MoeUnfinalized(shared=x, fc2=fc2, scales=scales, perm=perm)
    return x, res, post, comb, pre, w, EPS


def _rank_body(world, n, moe):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
        hc_post_collapse_norm,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        mapping = Mapping(world_size=world, tp_size=world, rank=rank)
        ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.ONESHOT, dtype=torch.bfloat16)
        lamport = LamportAllReduce(get_allreduce_workspace(mapping), rank, world)
        lamport.reference_sum = lambda t: ar(t)

        def fused(*a, **k):
            return hc_allreduce_post_collapse_norm(*a, lamport, **k)

        def ref(x, *a):
            return hc_post_collapse_norm(ar(x.finalize() if moe else x), *a)

        args = _operands(n, 3, rank, moe)
        hc_allreduce_post_collapse_norm.is_valid(*args, lamport)
        for g, w in zip(fused(*args), ref(*args)):
            torch.testing.assert_close(g, w, rtol=0, atol=0)
        # the op's own reference (float64 post/collapse/norm) within a band
        got, want = fused(*args), hc_allreduce_post_collapse_norm.reference(*args, lamport)
        torch.testing.assert_close(got[0].float(), want[0].float(), rtol=2e-2, atol=2e-2)
        # the NVFP4 copy of `h` (stock's FFN boundary ahead of the routed experts): the same launch's rows and scales
        # are `fp4_quantize(h, scale, 16, False, False)` bit for bit, and the other outputs do not change
        scale = (448.0 * 6.0 / ref(*args)[1].float().abs().max()).reshape(1).float()
        res_q, h_q, (fp4, sf) = fused(*args, nvfp4_scale=scale)
        for g, w in zip((res_q, h_q), ref(*args)):
            torch.testing.assert_close(g, w, rtol=0, atol=0)
        want_q, want_sf = torch.ops.trtllm.fp4_quantize(h_q, scale, 16, False, False)
        assert torch.equal(fp4.view(torch.uint8), want_q.view(torch.uint8))
        assert torch.equal(sf.view(torch.uint8), want_sf.reshape(-1).view(torch.uint8))
        if moe:
            # the permutation as the tep8 target hands it over: row 0 of a later tile's routing table (a view at
            # tile * 5 * width int32 entries into the table buffer), at every tile index the [3, 5, width] layout has
            for tile in range(3):
                width = -(-(args[0].perm.numel() + 1) // 4) * 4
                table = torch.full((3, 5, width), -7, dtype=torch.int32, device="cuda")
                table[tile, 0, : args[0].perm.numel()] = args[0].perm.reshape(-1)
                perm = table[tile, 0][: args[0].perm.numel()].view(args[0].perm.shape)
                viewed = MoeUnfinalized(
                    shared=args[0].shared, fc2=args[0].fc2, scales=args[0].scales, perm=perm
                )
                hc_allreduce_post_collapse_norm.is_valid(viewed, *args[1:], lamport)
                for g, w in zip(fused(viewed, *args[1:]), ref(*args)):
                    torch.testing.assert_close(g, w, rtol=0, atol=0)
        # graph replay on new data
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fused(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fused(*args)
        for step in range(10):
            # new partials in the captured buffers before each replay (rank- and step-specific), so a replay that
            # read an earlier round's Lamport payload would not match
            gx = torch.Generator(device="cuda").manual_seed(1000 * (step + 1) + rank)
            if moe:
                args[0].shared.copy_(
                    torch.randint(-64, 64, args[0].shared.shape, generator=gx, device="cuda") / 16
                )
                args[0].fc2.copy_(
                    torch.randint(-128, 128, args[0].fc2.shape, generator=gx, device="cuda") / 16
                )
            else:
                args[0].copy_(torch.randn(args[0].shape, generator=gx, device="cuda"))
            graph.replay()
            torch.cuda.synchronize()
            for g, w in zip(out, ref(*args)):
                torch.testing.assert_close(g, w, rtol=0, atol=0)
    except Exception:
        traceback.print_exc()
        raise
    return True


# Every certified cell is 4 ranks of one tray; the pool is sized to the cells' world.
_WORLDS = {c.spec["world"] for c in hc_allreduce_post_collapse_norm.CELLS}
assert _WORLDS == {4}, _WORLDS


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="needs 4 SM100/SM103/SM107 GPUs",
)
@pytest.mark.parametrize(
    "cell",
    hc_allreduce_post_collapse_norm.CELLS,
    ids=[c.why[:40] for c in hc_allreduce_post_collapse_norm.CELLS],
)
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_certified_cells(mpi_pool_executor, cell):
    """The fused launch over each cell, bit for bit against the engine's all-reduce + `hc_post_collapse_norm`."""
    s = cell.spec
    world = mpi_pool_executor.num_workers
    assert world == s["world"] and s["d"] == D
    results = mpi_pool_executor.map(_rank_body, *zip(*[(world, s["n"], s["moe"])] * world))
    for r in results:
        assert r is True


def _replica_boundary_graph():
    """Run under 24 MPI ranks. Compare all 39 inter-layer launches with the full-row TP8 kernel."""
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import (
        MnnvlLamportAllReduce,
        ReplicaLamportWorkspace,
    )

    world = MPI.COMM_WORLD
    mapping = Mapping(
        world_size=24, tp_size=8, rank=world.rank, gpus_per_node=4, moe_replica_size=3
    )
    torch.cuda.set_device(mapping.local_rank)
    regular = MnnvlLamportAllReduce(mapping)
    replica = ReplicaLamportWorkspace(mapping)
    rows = replica.rows
    full, res, post, comb, pre, norm, eps = _operands(6, 47, mapping.tp_rank, True)
    # Vary a non-owned row across receivers, but preserve TP agreement.
    res[(rows.stop % 6)].add_(1 + mapping.moe_replica_rank)
    args = (res, post, comb, pre, norm, eps)
    shard = MoeUnfinalized(full.shared[rows], full.fc2, full.scales[rows], full.perm[rows], replica)
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import mhc_allreduce_post_collapse_norm

    hints = (full.shared,)

    def quantized(partial):
        # V1 consumes MXFP8 at the next attention and prefetches O-B weights.
        return mhc_allreduce_post_collapse_norm(
            partial, *args, regular, mxfp8=True, l2_prefetch=hints
        )[2]

    def check_quantized(actual):
        for x, y in zip(actual, quantized(full)):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))

    check_quantized(quantized(shard))
    op = hc_allreduce_post_collapse_norm
    op.is_valid(shard, *args, regular)
    # Independent reference collectives use host tensors and run outside capture.
    tp = world.Split(mapping.moe_replica_rank, mapping.tp_rank)
    peers = world.Split(mapping.tp_rank, mapping.moe_replica_rank)

    def reference_sum(t):
        return torch.stack(tp.allgather(t.float().cpu())).sum(0).to(t)

    def reference_gather(t):
        return torch.cat(peers.allgather(t.cpu())).to(t)

    regular.reference_sum = reference_sum
    regular.reference_gather = reference_gather
    full_ref = op.reference(full, *args, regular)
    shard_ref = op.reference(shard, *args, regular)
    assert shard.replica_workspace is replica
    for actual, expected in zip(shard_ref, full_ref):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Warm the BF16 mode too. Change capacity and prefetch on just the
    # middle replica, and make a selected expert read beyond the original end.
    for got, want in zip(op(shard, *args, regular), shard_ref, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
    capacity = full.fc2.shape[0]
    expanded = torch.cat((full.fc2, full.fc2[:1].clone()))
    full.perm[2, 0] = capacity
    full = MoeUnfinalized(full.shared, expanded, full.scales, full.perm)
    if replica.replica == 1:
        hints = ()
    local_fc2 = expanded if replica.replica == 1 else expanded[:capacity]
    shard = MoeUnfinalized(shard.shared, local_fc2, shard.scales, shard.perm, replica)
    peers.Free()
    tp.Free()
    expected = op(full, *args, regular)
    actual = op(shard, *args, regular)
    for x, y in zip(actual, expected):
        assert torch.equal(x.view(torch.int16), y.view(torch.int16))

    # Each Lamport slot must see different data on successive uses within a replay.
    other, *_ = _operands(6, 84, mapping.tp_rank, True)
    other_shard = MoeUnfinalized(
        other.shared[rows], other.fc2, other.scales[rows], other.perm[rows], replica
    )
    shards = (shard, other_shard)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [op(shards[i % 2], *args, regular) for i in range(39)]
        packed = quantized(shard)
    for step in range(4):
        # Keep the captured views alive and change the payload on each replay.
        new, *_ = _operands(6, 51 + step, mapping.tp_rank, True)
        full.fc2[:capacity].copy_(new.fc2)
        full.fc2[capacity].copy_(new.fc2[step])
        full.shared.copy_(new.shared)
        other.fc2.copy_(new.fc2.flip(0))
        other.shared.copy_(-new.shared)
        references = (op(full, *args, regular), op(other, *args, regular))
        assert not torch.equal(references[0][0], references[1][0])
        graph.replay()
        check_quantized(packed)
        for i, actual in enumerate(outputs):
            for x, y in zip(actual, references[i % 2], strict=True):
                assert torch.equal(x.view(torch.int16), y.view(torch.int16))


def _check_pdl_edges(launch, count):
    """Only the first edge may be programmatic. DKG must publish before polling."""
    from cuda.bindings import driver

    marker = torch.zeros(1024, device="cuda")
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        marker.add_(1)
        launch()
    raw = graph.raw_cuda_graph()
    err, _, _, _, n = driver.cuGraphGetEdges(raw, 0)
    assert err == driver.CUresult.CUDA_SUCCESS and n == count, (err, n)
    err, src, dst, data, _ = driver.cuGraphGetEdges(raw, n)
    assert err == driver.CUresult.CUDA_SUCCESS
    targets = {int(node) for node in dst}
    programmatic = int(driver.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC)
    # These SM103 launches re-read the native PDL setting on every capture.
    # Only an exact "0" disables PDL there. Even "false" keeps the default on.
    pdl = os.environ.get("TRTLLM_ENABLE_PDL")
    for node, edge in zip(src, data, strict=True):
        expected = programmatic if pdl != "0" and int(node) not in targets else 0
        assert int(edge.type) == expected, (edge.type, expected, pdl)


def _dkg_obar_interleaved():
    """Alternate DKG and the split TP8 boundary on the same MNNVL workspace, including replay."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lowm import hc_dkg_obar
    from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MnnvlLamportAllReduce

    rank = MPI.COMM_WORLD.rank
    mapping = Mapping(world_size=8, tp_size=8, rank=rank, gpus_per_node=4)
    torch.cuda.set_device(mapping.local_rank)
    workspace = MnnvlLamportAllReduce(mapping)
    _, res, post, comb, pre, norm, eps = _operands(6, 11, rank, False)
    gen = torch.Generator(device="cuda").manual_seed(191 + rank)
    latent = torch.randn(6, 1024, generator=gen, device="cuda").bfloat16()
    weight = torch.randn(D, 1024, generator=gen, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.randint(121, 127, (D, 32), generator=gen, device="cuda", dtype=torch.uint8)
    global_scale = torch.tensor([256.0], device="cuda")

    original = os.environ.get("TRTLLM_ENABLE_PDL")
    try:
        for setting in ("0", "1", "false"):
            os.environ["TRTLLM_ENABLE_PDL"] = setting
            _check_pdl_edges(
                lambda: hc_dkg_obar(
                    latent, weight, scales, res, post, comb, pre, norm, eps, global_scale, workspace
                ),
                2,
            )
    finally:
        if original is None:
            os.environ.pop("TRTLLM_ENABLE_PDL", None)
        else:
            os.environ["TRTLLM_ENABLE_PDL"] = original

    # A contiguous offset view and a genuinely strided coefficient view.
    res = torch.cat((res.new_zeros(1), res.flatten()))[1:].view_as(res)
    post = torch.stack((post, post), dim=-1)[..., 0]

    def run():
        partial = mxfp8_lowm_linear(latent, weight, scales)
        reference = hc_allreduce_post_collapse_norm(
            partial, res, post, comb, pre, norm, eps, workspace, nvfp4_scale=global_scale
        )
        actual = hc_dkg_obar(
            latent, weight, scales, res, post, comb, pre, norm, eps, global_scale, workspace
        )
        return reference, actual

    def check(reference, actual):
        for x, y in zip((*reference[:2], *reference[2]), (*actual[:2], *actual[2])):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))

    check(*run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    # Grow the workspace between captures. Both reductions must keep the same
    # flag buffer within each graph, including when the older graph runs again.
    old_flags = workspace.dkg_buffers()[2]
    workspace.prepare(int(old_flags[2].item()) + 1)
    new_flags = workspace.dkg_buffers()[2]
    assert old_flags.data_ptr() != new_flags.data_ptr()
    check(*run())
    new_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(new_graph):
        new_outputs = run()

    graphs = ((graph, outputs), (new_graph, new_outputs))
    flags = (old_flags, new_flags)
    for index in (0, 1, 0, 1, 0, 1):
        active, inactive = flags[index], flags[1 - index]
        slot = active[0].item()
        saved = inactive.clone()
        latent.normal_(generator=gen)
        captured, result = graphs[index]
        captured.replay()
        check(*result)
        # The reference and DKG each advance the active triple buffer once.
        assert active[0].item() == (slot + 2) % 3
        assert torch.equal(inactive, saved)

    # Normal BF16 operands cancel to the smallest BF16 subnormal. Test
    # both the TP sum and the two K halves, independently of the reference.
    res.zero_()
    post.fill_(1)
    comb.zero_()
    weight.copy_(torch.ones_like(weight, dtype=torch.bfloat16))
    scales.fill_(127)
    latent.zero_()
    info = torch.finfo(latent.dtype)
    if rank == 0:
        latent[:2, 0] = info.tiny * (1 + info.eps)  # BF16 bits 0x0081
        latent[1, 512] = -info.tiny  # BF16 bits 0x8080
    if rank == 1:
        latent[0, 0] = -info.tiny
    graph.replay()
    bits = outputs[1][0][:2].view(torch.int16)
    torch.testing.assert_close(bits, torch.ones_like(bits), rtol=0, atol=0)


def _run_fabric(size):
    """The controller and the standalone MPI launch use the same fail-fast driver."""
    world = MPI.COMM_WORLD
    try:
        assert size in (8, 24) and world.size == size
        assert torch.cuda.device_count() == 4
        device = world.rank % 4
        torch.cuda.set_device(device)
        assert torch.cuda.get_device_capability() == (10, 3)
        ids = world.allgather(
            (MPI.Get_processor_name(), str(torch.cuda.get_device_properties(device).uuid))
        )
        assert len(set(ids)) == size
        assert len({host for host, _ in ids}) == size // 4
        assert all(host == ids[i - i % 4][0] for i, (host, _) in enumerate(ids))

        if size == 24:
            _replica_boundary_graph()
        else:
            _dkg_obar_interleaved()
        torch.cuda.synchronize()
        world.Barrier()
        return world.rank
    except BaseException:
        traceback.print_exc(file=sys.__stderr__)
        sys.__stderr__.flush()
        world.Abort(1)
        raise


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    if _run_fabric(world.size) == 0:
        print(f"PASSED {world.size}")
