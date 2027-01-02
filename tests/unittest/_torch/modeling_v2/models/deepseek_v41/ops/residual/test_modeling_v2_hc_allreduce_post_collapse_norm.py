# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank test of the hc_allreduce_post_collapse_norm entry against `AllReduce` + `hc_post_collapse_norm`.

Four ranks of one tray (`mpi_pool_executor`); the 16-rank cells are in the `_mnnvl16` file.
"""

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
from tensorrt_llm._torch.modules.mhc.mhc_lowm import (
    LamportAllReduce,
    MnnvlLamportAllReduce,
    MoeUnfinalized,
    ObUnprojected,
    defer_ob_projection,
)
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 4
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
        reason="needs 4 SM100/SM103/SM107 GPUs",
    ),
]

D, EPS = 5120, 1e-6


def _trtllm():
    """``torch.ops.trtllm``, named only in a nested function."""

    def namespace():
        return torch.ops.trtllm

    return namespace()


def _ob_partial(n, k, gx) -> ObUnprojected:
    """A rank's attention latent `[n, k]` bf16 with its O-B shard (E4M3 `[D, k]`, linear UE8M0 scales `[D, k / 32]`)
    deferred into the boundary (`defer_ob_projection`, as the tep8 attention's decode tail hands it over)."""
    latent = torch.randn(n, k, generator=gx, device="cuda").bfloat16()
    weight = (torch.randn(D, k, generator=gx, device="cuda") * 2).to(torch.float8_e4m3fn)
    scale = torch.randint(118, 124, (D, k // 32), generator=gx, device="cuda").to(torch.uint8)
    ob = defer_ob_projection(latent, weight, scale)
    assert ob is not None, "the fused O-B launch tiles the cell's O-B shard"
    return ob


def _ob_projected(ob: ObUnprojected) -> torch.Tensor:
    """The rank's bf16 partial as the attention projects it without the deferral: the low-M O-B GEMM."""
    from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear

    return mxfp8_lowm_linear(ob.o_lat, ob.weight, ob.scale_lin)


def _fused_ob(x, lamport) -> bool:
    """Whether the boundary projects `x` in the fused O-B launch (obar: SM107, or an SM103 six-row workspace)."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import obar_sm107

    return (
        isinstance(x, ObUnprojected)
        and getattr(lamport, "obar_ring", None) is not None
        and x.o_lat.shape[0] <= obar_sm107.MAX_ROWS
    )


def _agree(got, want, fused_ob: bool) -> None:
    """Bit for bit, or after the fused O-B (an FP32 order change of the O-B sums) within 4 bf16 ulps of each row's
    largest value with at most 1% of the values differing."""
    for g, w in zip(got, want):
        if not fused_ob:
            torch.testing.assert_close(g, w, rtol=0, atol=0)
            continue
        gf, wf = g.float().flatten(0, -2), w.float().flatten(0, -2)
        bound = 4 * 2.0**-8 * wf.abs().amax(-1, keepdim=True)
        assert bool(((gf - wf).abs() <= bound).all()), float((gf - wf).abs().max())
        assert float((gf != wf).float().mean()) <= 0.01


def _partial(x, moe):
    """The rank's bf16 partial the all-reduce sums (the unfused reference's input)."""
    if isinstance(x, ObUnprojected):
        return _ob_projected(x)
    return x.finalize() if moe else x


def _refresh(x, moe, gx) -> None:
    """New partials in the captured buffers before a replay."""
    if isinstance(x, ObUnprojected):
        x.o_lat.copy_(torch.randn(x.o_lat.shape, generator=gx, device="cuda"))
    elif moe:
        x.shared.copy_(torch.randint(-64, 64, x.shared.shape, generator=gx, device="cuda") / 16)
        x.fc2.copy_(torch.randint(-128, 128, x.fc2.shape, generator=gx, device="cuda") / 16)
    else:
        x.copy_(torch.randn(x.shape, generator=gx, device="cuda"))


def _operands(n, seed, rank, moe, ob_k=0):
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
    if ob_k:
        x = _ob_partial(n, ob_k, gx)
    return x, res, post, comb, pre, w, EPS


def _rank_body(world, n, moe, ob_k=0, mnnvl=False):
    import os

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
        hc_post_collapse_norm,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    saved = {k: os.environ.get(k) for k in ("TLLM_TEST_MNNVL", "TRTLLM_FORCE_MNNVL_AR")}
    try:
        mapping = Mapping(world_size=world, tp_size=world, rank=rank)
        if mnnvl:
            # the boundaries' own fabric (MNNVL) workspace of one tray, as a group spanning trays gets it
            os.environ.update({k: "1" for k in saved})
            lamport = MnnvlLamportAllReduce(mapping)

            def ar(t):
                return _rank_order_sum(MPI.COMM_WORLD, t)
        else:
            ar = AllReduce(
                mapping=mapping, strategy=AllReduceStrategy.ONESHOT, dtype=torch.bfloat16
            )
            lamport = LamportAllReduce(get_allreduce_workspace(mapping), rank, world)
        lamport.reference_sum = lambda t: ar(t)

        def fused(*a, **k):
            return hc_allreduce_post_collapse_norm(*a, lamport, **k)

        def ref(x, *a):
            return hc_post_collapse_norm(ar(_partial(x, moe)), *a)

        args = _operands(n, 3, rank, moe, ob_k)
        hc_allreduce_post_collapse_norm.is_valid(*args, lamport)
        fused_ob = _fused_ob(args[0], lamport)
        _agree(fused(*args), ref(*args), fused_ob)
        if fused_ob:
            assert _same_on_every_rank(MPI.COMM_WORLD, fused(*args))
        # the op's own reference (float64 post/collapse/norm) within a band
        got, want = fused(*args), hc_allreduce_post_collapse_norm.reference(*args, lamport)
        torch.testing.assert_close(got[0].float(), want[0].float(), rtol=2e-2, atol=2e-2)
        # the NVFP4 copy of `h` (stock's FFN boundary ahead of the routed experts): the same launch's rows and scales
        # are `fp4_quantize(h, scale, 16, False, False)` bit for bit, and the other outputs do not change
        scale = (448.0 * 6.0 / ref(*args)[1].float().abs().max()).reshape(1).float()
        res_q, h_q, (fp4, sf) = fused(*args, nvfp4_scale=scale)
        _agree((res_q, h_q), ref(*args), fused_ob)
        want_q, want_sf = _trtllm().fp4_quantize(h_q, scale, 16, False, False)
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
            _refresh(args[0], moe, gx)
            graph.replay()
            torch.cuda.synchronize()
            _agree(out, ref(*args), fused_ob)
            if fused_ob:
                _agree(out, fused(*args), False)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return True


# The certified cells: 4 ranks of one tray (the pool is sized to their world); the 16-rank ones run as an MPI job.
_POOL_CELLS = [c for c in hc_allreduce_post_collapse_norm.CELLS if c.spec["world"] == 4]
assert all(c.spec["world"] in (4, 16) for c in hc_allreduce_post_collapse_norm.CELLS)


def _rank_order_sum(comm, t: torch.Tensor) -> torch.Tensor:
    """The group's sum as the kernel specifies it: every rank's bf16 partial added in fp32 in rank order, one bf16
    rounding (exchanged over MPI on the host, independent of any device all-reduce)."""
    parts = comm.allgather(t.detach().cpu())
    acc = torch.zeros(parts[0].shape, dtype=torch.float32)
    for part in parts:
        acc += part.float()
    return acc.bfloat16().to(t.device)


def _same_on_every_rank(comm, tensors) -> bool:
    """Whether every rank holds the same bytes (the two TP16 attention replicas consume these outputs)."""
    import hashlib

    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return len(set(comm.allgather(digest.hexdigest()))) == 1


@pytest.mark.parametrize("cell", _POOL_CELLS, ids=[c.why[:40] for c in _POOL_CELLS])
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_certified_cells(mpi_pool_executor, cell):
    """The fused launch over each cell, bit for bit against the engine's all-reduce + `hc_post_collapse_norm`."""
    s = cell.spec
    world = mpi_pool_executor.num_workers
    assert world == s["world"] and s["d"] == D
    results = mpi_pool_executor.map(
        _rank_body,
        *zip(*[(world, s["n"], s["moe"], s.get("ob_k", 0), s.get("mnnvl", False))] * world),
    )
    for r in results:
        assert r is True
