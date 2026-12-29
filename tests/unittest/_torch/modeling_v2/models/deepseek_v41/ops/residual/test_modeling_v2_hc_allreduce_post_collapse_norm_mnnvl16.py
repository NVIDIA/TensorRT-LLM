# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hc_allreduce_post_collapse_norm entry's 16-rank fabric cells against the rank-order sum and the plain boundary.

One MPI job of 16 ranks, four per tray: `srun -N 4 --ntasks-per-node 4 --mpi pmix python -m pytest <this file>`.
"""

import traceback

import pytest
import torch
from mpi4py import MPI
from test_modeling_v2_hc_allreduce_post_collapse_norm import (
    D,
    _agree,
    _fused_ob,
    _operands,
    _partial,
    _rank_order_sum,
    _refresh,
    _same_on_every_rank,
    _trtllm,
)

from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_allreduce_post_collapse_norm import (  # noqa: E501
    hc_allreduce_post_collapse_norm,
)
from tensorrt_llm._torch.modules.mhc.mhc_lowm import (
    MnnvlLamportAllReduce,
    MoeUnfinalized,
    mhc_lamport_allreduce,
)
from tensorrt_llm.mapping import Mapping

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 4
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
        or MPI.COMM_WORLD.Get_size() != 16,
        reason="an MPI job of 16 SM100/SM103/SM107 ranks, four per tray "
        "(srun -N 4 --ntasks-per-node 4 --mpi pmix)",
    ),
]

_MNNVL16_CELLS = [c for c in hc_allreduce_post_collapse_norm.CELLS if c.spec["world"] == 16]


def _poison_unnamed(x: MoeUnfinalized) -> MoeUnfinalized:
    """The same MoE partial with NaN in every FC2 row no (token, k) names and in the routing weight of every slot
    whose expert is on another rank (perm -1): the boundary must read neither."""
    named = torch.zeros(x.fc2.shape[0], dtype=torch.bool, device=x.fc2.device)
    named[x.perm[x.perm >= 0].long()] = True
    fc2 = x.fc2.clone()
    fc2[~named] = float("nan")
    scales = x.scales.clone()
    scales[x.perm < 0] = float("nan")
    return MoeUnfinalized(shared=x.shared, fc2=fc2, scales=scales, perm=x.perm)


def _recorded(module, name: str, calls: list):
    """Patch `module.name` to append each call's bound arguments (by name) to `calls` and run it."""
    import inspect
    from unittest.mock import patch

    fn = getattr(module, name)
    signature = inspect.signature(fn)

    def run(*a, **k):
        bound = signature.bind(*a, **k)
        bound.apply_defaults()
        calls.append(bound.arguments)
        return fn(*a, **k)

    return patch.object(module, name, run)


def _mnnvl16_rank_body(world, n, moe, tp=None, ob_k=0, six_rows=False):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
        hc_post_collapse_norm,
    )

    tp = tp or world
    rank = MPI.COMM_WORLD.Get_rank()
    comm = MPI.COMM_WORLD.Split(rank // tp, rank)  # the TP group: 16 ranks, or 8 over two trays
    gpn = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpn)
    mapping = Mapping(
        world_size=world, tp_size=tp, pp_size=world // tp, rank=rank, gpus_per_node=gpn
    )
    assert mapping.is_multi_node(), "a group over trays"
    lamport = mhc_lamport_allreduce(mapping, AllReduceStrategy.MNNVL)
    assert isinstance(lamport, MnnvlLamportAllReduce) and lamport.nranks == tp
    if six_rows:
        lamport.enable_sm103_six_rows()
    lamport.reference_sum = lambda t: _rank_order_sum(comm, t)
    library = AllReduce(mapping=mapping, strategy=AllReduceStrategy.MNNVL, dtype=torch.bfloat16)
    scale = None  # the NVFP4 copy's global scale where the cell's launch writes one

    def fused(*a, **k):
        return hc_allreduce_post_collapse_norm(*a, lamport, nvfp4_scale=scale, **k)[:2]

    def ref(x, *a):
        return hc_post_collapse_norm(_rank_order_sum(comm, _partial(x, moe)), *a)

    def agree(got, want):
        _agree(got, want, fused_ob)

    def library_ok(got, want):
        """The library's sum need not be the rank-order one bit for bit; it must stay a correct sum (one bf16 step)
        while the boundary's launches interleave with it."""
        torch.testing.assert_close(got.float(), want.float(), rtol=2**-7, atol=1e-3)
        return torch.equal(got, want)

    args = _operands(n, 5, rank, moe, ob_k)
    hc_allreduce_post_collapse_norm.is_valid(*args, lamport)
    fused_ob = _fused_ob(args[0], lamport)
    if six_rows and ob_k:
        # the six-row O-B launch is the FFN entry's: it also writes the routed experts' NVFP4 input, as fp4_quantize
        scale = (448.0 * 6.0 / ref(*args)[1].float().abs().max()).reshape(1).float()
        _, h, (fp4, sf) = hc_allreduce_post_collapse_norm(*args, lamport, nvfp4_scale=scale)
        want_q, want_sf = _trtllm().fp4_quantize(h, scale, 16, False, False)
        assert torch.equal(fp4.view(torch.uint8), want_q.view(torch.uint8))
        assert torch.equal(sf.view(torch.uint8), want_sf.reshape(-1).view(torch.uint8))
    agree(fused(*args), ref(*args))
    assert _same_on_every_rank(comm, fused(*args))
    # SM107 takes the SM100-family schedule of the boundary kernel (cluster mbarrier exchange, hand-over warp, early
    # MoE rows); the stock SM107 schedule computes the same bits
    from unittest.mock import patch

    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    with patch.object(mhc_lowm, "_boundary_schedule_sm", lambda: False):
        agree(fused(*args), ref(*args))
    # the library's MNNVL all-reduce of the same group, on its own workspace, interleaved with the boundary's
    y = torch.randn(
        n, D, generator=torch.Generator(device="cuda").manual_seed(77 + rank), device="cuda"
    )
    y = y.bfloat16()
    lib_bitwise = library_ok(library(y), _rank_order_sum(comm, y))
    agree(fused(*args), ref(*args))
    if moe:
        agree(fused(_poison_unnamed(args[0]), *args[1:]), ref(*args))

    def replays(x, steps):
        """CUDA-graph replays of the boundary over `x` on new data, each rank arriving late by its own (rank, step)
        delay; whether the library's sums were rank-order sums bit for bit."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fused(x, *args[1:])
            library(y)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fused(x, *args[1:])
            lib_out = library(y)
        bitwise = True
        for step in range(steps):
            gx = torch.Generator(device="cuda").manual_seed(1000 * (step + 1) + rank % tp)
            _refresh(x, moe, gx)
            y.copy_(torch.randn(y.shape, generator=gx, device="cuda"))
            torch.cuda.synchronize()
            comm.Barrier()
            torch.cuda._sleep(((rank * 7 + step * 5) % 16) * 4000)  # up to ~60 us of skew
            graph.replay()
            torch.cuda.synchronize()
            agree(out, ref(*args))
            bitwise = library_ok(lib_out, _rank_order_sum(comm, y)) and bitwise
            assert _same_on_every_rank(comm, out)
        return bitwise

    lib_bitwise = replays(args[0], 16) and lib_bitwise
    if six_rows and moe and mhc_lowm._ENABLE_PDL:
        # The low-latency decode's form behind a captured CuTe FC2 (BF16 routing weights): the residual and routes
        # load before the wait, and 16 ranks read their peers before the clear; the same bits
        from tensorrt_llm._torch.kernels.blackwell.mhc import rsar
        from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

        lamport.enable_sm103_six_rows(early_routes=True)
        x = args[0]
        x = MoeUnfinalized(shared=x.shared, fc2=x.fc2, scales=x.scales.bfloat16(), perm=x.perm)
        launches = []
        with patch.object(decode_moe, "precedes", lambda fc2: (True, "behind a CuTe FC2")):
            with _recorded(rsar, "rsar_forward", launches):
                lib_bitwise = replays(x, 8) and lib_bitwise
        assert launches and all(a["early_routes"] for a in launches)
        assert all(a["early_poll"] == (tp == 16) for a in launches)
    if six_rows and ob_k and mhc_lowm._ENABLE_PDL:
        # A TP16 attention replica's O-B boundary reads its peers before it clears the retired slot: the same bits
        from tensorrt_llm._torch.kernels.blackwell.mhc import obar_sm107

        lamport.enable_sm103_six_rows(ob_early_reads=True)
        launches = []
        with _recorded(obar_sm107, "obar_forward", launches):
            lib_bitwise = replays(args[0], 8) and lib_bitwise
        assert launches and all(a["early_reads"] for a in launches)
    if rank == 0:
        print(
            f"mnnvl16 n {n} moe {moe} ob_k {ob_k}: library MNNVL sum == rank-order sum bit for bit: "
            f"{lib_bitwise}"
        )
    return True


@pytest.mark.parametrize("cell", _MNNVL16_CELLS, ids=[c.why[:40] for c in _MNNVL16_CELLS])
def test_mnnvl16_cells(cell):
    """The 16-rank fabric cells (and the TP16 layout's 8-rank attention groups over two trays), on this MPI job's 16
    ranks."""
    s = cell.spec
    assert s["world"] == MPI.COMM_WORLD.Get_size() and s["d"] == D
    six_rows = s.get("sm103_six_rows", False)
    if six_rows and torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("the SM103 six-row boundaries")
    try:
        body = _mnnvl16_rank_body(
            s["world"], s["n"], s["moe"], s.get("tp"), s.get("ob_k", 0), six_rows
        )
        assert body is True
    except Exception:
        traceback.print_exc()
        raise
