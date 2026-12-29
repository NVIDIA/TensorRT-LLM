# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`tep_finalize_allreduce.build_tp_sum` (the plain Lamport TP sum) on 4 ranks, bit for bit.

Four processes, one GPU each, an NCCL group. Each rank holds a bf16 partial `[rows, 2560]` with
-0.0 lanes and values over 2^-12..2^8, at a row pitch wider than the row (a column view, as the
output projection's partial can be). For rows 1, 4, 16, 20 and 32:

* eagerly, three launches: every rank's output equals the reference (each rank's partial, -0.0
  as +0.0, summed in fp32 in rank order, rounded once), and the four ranks' outputs are equal;
* replayed from one CUDA graph of three launches over fresh operands, with one rank held back
  3-40 us before each replay;
* replayed back to back from one CUDA graph of `CYCLES` x 3 launches with a sleep before each
  launch on a rotating rank (each slot reused within and across replays): every launch of every
  replay equals the reference (counted on the device);
* graphs of 1, 2, 4 and 5 launches (counts a captured host slot would repeat at the seam between
  replays), replayed back to back with an eager launch after some replays: every launch equals
  the reference, then `REPLAYS` replays with nothing between them end within a deadline (no
  hang) and the last one's outputs equal the reference. The slots come from device counters, so
  the rotation continues across replays and eager launches.

Both PDL release points (`early` False / True) run."""

import os
import random
import socket
import time

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import tep_finalize_allreduce as op

WORLD = op.WORLD
REPLAYS = int(os.environ.get("QWEN4_EXP_TPSUM_REPLAYS", "200"))
CYCLES = 4
ROWS = (1, 4, 16, 20, op.TP_SUM_MAX_ROWS)

pytestmark = pytest.mark.no_xdist
#: The distributed case only: `test_takes` and the operand checks run without a GPU.
_GPUS = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < WORLD
    or torch.cuda.get_device_capability() != (10, 3),
    reason="the Lamport TP sum is certified on 4 SM103 GPUs of one NVLink domain",
)


def _partial(gen, rows: int, device):
    scale = torch.exp2(torch.randint(-12, 9, [rows, 1], generator=gen).float())
    wide = (torch.randn([rows, op.HIDDEN + 64], generator=gen) * scale).to(torch.bfloat16)
    wide[:, ::37] = -0.0
    return wide.to(device)[:, : op.HIDDEN]


def _reference(mine):
    import torch.distributed as dist

    everyone = [None] * WORLD
    dist.all_gather_object(everyone, mine.cpu())
    return op.tp_sum_reference([t.to(mine.device) for t in everyone])


def _wait(what: str, seconds: float = 180.0) -> None:
    """Wait for the current stream on the host with a deadline: a slot reused before its reader
    cleaned it hangs the poll, which a plain synchronize would wait for forever."""
    done = torch.cuda.Event()
    done.record()
    deadline = time.monotonic() + seconds
    while not done.query():
        assert time.monotonic() < deadline, f"{what}: not done after {seconds:.0f} s (a hang)"
        time.sleep(0.005)


def _bad(outs, want) -> torch.Tensor:
    return sum(
        (got.view(torch.int16) != ref.view(torch.int16)).sum() for got, ref in zip(outs, want)
    )


def _check(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    same = got.view(torch.int16) == want.view(torch.int16)
    assert bool(same.all()), f"{name}: {int((~same).sum())} of {same.numel()} lanes differ"


def _rank_main(rank: int, port: int) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=WORLD)
    try:
        device = torch.device("cuda", rank)
        gen = torch.Generator().manual_seed(20261126 + rank)
        rnd = random.Random(20261126)
        for early in (False, True):
            s = op.build_tp_sum(rank, use_pdl=True, early=early)
            for rows in ROWS:
                tag = f"{rows} rows, early={early}"
                for k in range(op.SLOTS):
                    x = _partial(gen, rows, device)
                    got = s(x)
                    _check(f"eager {tag}, launch {k}", got, _reference(x))
                    everyone = [torch.empty_like(got) for _ in range(WORLD)]
                    dist.all_gather(everyone, got)
                    for r, other in enumerate(everyone):
                        _check(f"eager {tag}, launch {k}, rank {r}", got, other)
                static = [_partial(gen, rows, device) for _ in range(op.SLOTS)]
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                    outs = [s(static[k]) for k in range(op.SLOTS)]
                torch.cuda.current_stream().wait_stream(stream)
                for i in range(REPLAYS):
                    for d in static:
                        d.copy_(_partial(gen, rows, device))
                    late = rnd.randrange(WORLD)
                    delay = rnd.uniform(3, 40)
                    if late == rank:
                        torch.cuda._sleep(int(delay * 1900))
                    graph.replay()
                    for k in range(op.SLOTS):
                        _check(f"replay {i} {tag}, slot {k}", outs[k], _reference(static[k]))
                launches = op.SLOTS * CYCLES
                fixed = [_partial(gen, rows, device) for _ in range(launches)]
                want = [_reference(x) for x in fixed]
                graph = torch.cuda.CUDAGraph()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                    outs = []
                    for i in range(launches):
                        if i % WORLD == rank:
                            torch.cuda._sleep(20000)
                        outs.append(s(fixed[i]))
                torch.cuda.current_stream().wait_stream(stream)
                bad = torch.zeros((), dtype=torch.int64, device=device)
                for _ in range(REPLAYS):
                    graph.replay()
                    for got, ref in zip(outs, want):
                        bad += (got.view(torch.int16) != ref.view(torch.int16)).sum()
                assert int(bad.item()) == 0, f"back to back {tag}: {int(bad.item())} lanes differ"
                for n in (1, 2, 4, 5):
                    seam = f"{n} launches a graph, {tag}"
                    xs = [_partial(gen, rows, device) for _ in range(n)]
                    want = [_reference(x) for x in xs]
                    extra = _partial(gen, rows, device)
                    extra_want = _reference(extra)
                    graph = torch.cuda.CUDAGraph()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                        outs = []
                        for i in range(n):
                            if i % WORLD == rank:
                                torch.cuda._sleep(5000)
                            outs.append(s(xs[i]))
                    torch.cuda.current_stream().wait_stream(stream)
                    bad = torch.zeros((), dtype=torch.int64, device=device)
                    for i in range(REPLAYS):
                        graph.replay()
                        bad += _bad(outs, want)
                        if i % 7 == 3:  # an eager launch between two replays
                            bad += _bad([s(extra)], [extra_want])
                    _wait(f"replays of {seam}")
                    assert int(bad.item()) == 0, f"{seam}: {int(bad.item())} lanes differ"
                    for _ in range(REPLAYS):
                        graph.replay()
                    _wait(f"back-to-back replays of {seam}")
                    assert int(_bad(outs, want).item()) == 0, f"{seam}: the last replay differs"
        torch.cuda.synchronize(device)
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@_GPUS
def test_plain_tp_sum_matches_its_reference():
    import torch.multiprocessing as mp

    mp.spawn(_rank_main, args=(_free_port(),), nprocs=WORLD, join=True)


@pytest.mark.cpu_only
def test_takes():
    x = torch.empty(op.TP_SUM_MAX_ROWS, op.HIDDEN + 64, dtype=torch.bfloat16)[:, : op.HIDDEN]
    assert op.TepTpSum.takes(x)
    assert not op.TepTpSum.takes(
        torch.empty(op.TP_SUM_MAX_ROWS + 1, op.HIDDEN, dtype=torch.bfloat16)
    )
    assert not op.TepTpSum.takes(torch.empty(4, op.HIDDEN, dtype=torch.float32))
    assert not op.TepTpSum.takes(torch.empty(4, 2048, dtype=torch.bfloat16))


@pytest.mark.cpu_only
@pytest.mark.parametrize("given", ["shared", "gate"])
def test_the_shared_launch_needs_both_operands(given):
    """The fused finalize's shared addend comes with its gate: one without the other is refused
    with the layout error (not an AttributeError on the missing operand's dtype)."""
    finar = object.__new__(op.TepFinar)
    finar.fn = finar.fn_shared = object()  # both launches "built"
    rows = 4
    fc2 = torch.zeros(8, op.HIDDEN, dtype=torch.bfloat16)
    wts = torch.zeros(rows, op.TOP_K, dtype=torch.bfloat16)
    perm = torch.zeros(rows, op.TOP_K, dtype=torch.int32)
    shared = torch.zeros(rows, op.HIDDEN, dtype=torch.float32)
    gate = torch.zeros(rows, 1, dtype=torch.bfloat16)
    assert finar.takes_shared(shared, gate, rows)
    assert not finar.takes_shared(shared if given == "shared" else None,
                                  gate if given == "gate" else None, rows)  # fmt: skip
    one = dict(shared=shared) if given == "shared" else dict(gate=gate)
    with pytest.raises(RuntimeError, match="shared and gate must be given together"):
        finar(fc2, wts, perm, rows, 0, **one)


@pytest.mark.cpu_only
@pytest.mark.parametrize("builder", ["build", "build_tp_sum"])
@pytest.mark.parametrize("fail_site", ["compile", "workspace", "world"])
def test_rank_local_compile_failure_raises_on_every_rank(monkeypatch, builder, fail_site):
    """If `_compile` or workspace allocation fails on one rank after symmetric-memory setup,
    every rank still enters the `ReduceOp.MIN` readiness `all_reduce` using the pre-allocated
    vote tensor and raises instead of hanging its peers."""
    import torch.distributed as dist

    from tensorrt_llm._errors import RuntimeInitError

    votes = []
    monkeypatch.setattr(op, "_retained_targets", [])
    cur_rank = {"value": 0}

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: op.WORLD)
    monkeypatch.setattr(dist, "get_rank", lambda: cur_rank["value"])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    cpu_dev = torch.device("cpu")
    from types import SimpleNamespace

    monkeypatch.setattr(op.torch, "device", lambda *a, **kw: cpu_dev)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **kw: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(op, "_check_rank_config_agreement", lambda *a, **kw: None)
    monkeypatch.setattr(
        op,
        "_alloc_symmetric",
        lambda shape, world, rank, dev, mapping, vote, setup: (
            torch.empty(1, dtype=torch.bfloat16),
            [torch.empty(1, dtype=torch.bfloat16) for _ in range(world)],
            [0] * world,
            None,
        ),
    )

    def fake_all_reduce(t, op=None, group=None):
        assert op == dist.ReduceOp.MIN
        votes.append(int(t.item()))
        if fail_site == "world":
            raise RuntimeError("broken WORLD")
        # Simulate rank 1 failing: MIN across the group is 0 on every rank.
        t.fill_(0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    orig_zeros = torch.zeros

    def fake_zeros(shape, *a, **kw):
        if fail_site == "workspace" and cur_rank["value"] == 1 and shape != 4:
            raise RuntimeError("synthetic rank-1 workspace OOM")
        return orig_zeros(shape, *a, **kw)

    monkeypatch.setattr(op.torch, "zeros", fake_zeros)

    def fake_compile(rank, *a, **kw):
        if fail_site == "compile" and rank == 1:
            raise ValueError("synthetic rank-1 compile failure")
        return object()

    monkeypatch.setattr(op, "_compile", fake_compile)

    for rank in range(op.WORLD):
        cur_rank["value"] = rank
        exc_type = ValueError if (rank == 1 and fail_site == "compile") else RuntimeError
        match = "synthetic rank-1" if rank == 1 else "failed on a peer rank"
        if fail_site == "world":
            exc_type, match = RuntimeInitError, "WORLD"
        with pytest.raises(exc_type, match=match):
            if builder == "build":
                op.build(rank, False)
            else:
                op.build_tp_sum(rank, False)
    assert votes == ([1] * op.WORLD if fail_site == "world" else [1, 0, 1, 1])


@pytest.mark.cpu_only
@pytest.mark.parametrize("builder", ["build", "build_tp_sum"])
@pytest.mark.parametrize("fail_site", ["empty", "fill"])
def test_rank_local_symmetric_alloc_failure_skips_rendezvous_on_every_rank(
    monkeypatch, builder, fail_site
):
    """If local symmetric-buffer allocation or initialization fails on one rank, every rank
    votes on the TP group first and raises without entering `symm_mem.rendezvous`."""
    from types import SimpleNamespace

    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    votes = []
    rendezvous_calls = []
    compile_calls = []
    cur_rank = {"value": 0}
    cpu_dev = torch.device("cpu")

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: op.WORLD)
    monkeypatch.setattr(dist, "get_rank", lambda: cur_rank["value"])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(op.torch, "device", lambda *a, **kw: cpu_dev)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **kw: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(op, "_check_rank_config_agreement", lambda *a, **kw: None)

    class _FailingFillBuffer:
        def view(self, _dtype):
            raise RuntimeError("synthetic rank-1 symm_mem fill failure")

    def fake_empty(shape, dtype, device):
        if fail_site == "empty" and cur_rank["value"] == 1:
            raise RuntimeError("synthetic rank-1 symm_mem OOM")
        if fail_site == "fill" and cur_rank["value"] == 1:
            return _FailingFillBuffer()
        return torch.empty(shape, dtype=dtype, device="cpu")

    def forbidden_rendezvous(*a, **kw):
        rendezvous_calls.append(cur_rank["value"])
        raise AssertionError("rendezvous must not be called after local preparation failure")

    def fake_all_reduce(t, op=None, group=None):
        assert op == dist.ReduceOp.MIN
        votes.append(int(t.item()))
        # Simulate rank 1 failing local preparation: MIN across TP group is 0 on every rank.
        t.fill_(0)

    def forbidden_compile(*a, **kw):
        compile_calls.append(cur_rank["value"])
        raise AssertionError("_compile must not run after symmetric allocation failure")

    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", forbidden_rendezvous)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(op, "_compile", forbidden_compile)

    for rank in range(op.WORLD):
        cur_rank["value"] = rank
        match = "synthetic rank-1" if rank == 1 else "failed on a peer rank"
        with pytest.raises(RuntimeError, match=match):
            if builder == "build":
                op.build(rank, False)
            else:
                op.build_tp_sum(rank, False)

    assert votes == [1, 0, 1, 1]
    assert rendezvous_calls == []
    assert compile_calls == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("builder", ["build", "build_tp_sum"])
def test_rank_local_symmetric_peer_map_failure_raises_on_every_rank(monkeypatch, builder):
    """If peer-buffer mapping fails on one rank after `symm_mem.rendezvous`, every rank agrees
    via `ReduceOp.MIN` and raises before entering workspace allocation or `_compile`."""
    from types import SimpleNamespace

    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    pre_votes = []
    post_votes = []
    rendezvous_calls = []
    compile_calls = []
    cur_rank = {"value": 0}
    rank_ar_round = {"value": 0}
    cpu_dev = torch.device("cpu")

    class _Handle:
        def __init__(self, buf):
            self._buf = buf

        def get_buffer(self, p, shape, dtype):
            if cur_rank["value"] == 1:
                raise RuntimeError("synthetic rank-1 get_buffer failure")
            return self._buf

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: op.WORLD)
    monkeypatch.setattr(dist, "get_rank", lambda: cur_rank["value"])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(op.torch, "device", lambda *a, **kw: cpu_dev)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **kw: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(op, "_check_rank_config_agreement", lambda *a, **kw: None)
    monkeypatch.setattr(
        symm_mem,
        "empty",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device="cpu"),
    )

    def fake_rendezvous(buf, group=None):
        rendezvous_calls.append(cur_rank["value"])
        return _Handle(buf)

    def fake_all_reduce(t, op=None, group=None):
        assert op == dist.ReduceOp.MIN
        if rank_ar_round["value"] == 0:
            pre_votes.append(int(t.item()))
            rank_ar_round["value"] = 1
            # Local prep succeeded on all ranks -> MIN stays 1.
        else:
            post_votes.append(int(t.item()))
            # Rank 1 failed get_buffer -> MIN is 0 on all ranks.
            t.fill_(0)

    def forbidden_compile(*a, **kw):
        compile_calls.append(cur_rank["value"])
        raise AssertionError("_compile must not run after peer mapping failure")

    monkeypatch.setattr(symm_mem, "rendezvous", fake_rendezvous)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(op, "_compile", forbidden_compile)

    for rank in range(op.WORLD):
        cur_rank["value"] = rank
        rank_ar_round["value"] = 0
        match = "synthetic rank-1" if rank == 1 else "failed on a peer rank"
        with pytest.raises(RuntimeError, match=match):
            if builder == "build":
                op.build(rank, False)
            else:
                op.build_tp_sum(rank, False)

    assert pre_votes == [1, 1, 1, 1]
    assert rendezvous_calls == [0, 1, 2, 3]
    assert post_votes == [1, 0, 1, 1]
    assert compile_calls == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail_site", ["map", "view", "rollback"])
def test_mnnvl_post_export_failure_raises_on_every_rank(monkeypatch, fail_site):
    """Every rank votes after handle exchange, including a rank that fails to map a peer."""
    from types import SimpleNamespace

    import torch.distributed as dist

    import tensorrt_llm._torch.distributed.mnnvl_memory as mnnvl_mod
    from tensorrt_llm._errors import RuntimeInitError
    from tensorrt_llm._torch.distributed.communicator import Distributed

    votes = []
    closed = []
    retained = []
    monkeypatch.setattr(op, "_retained_targets", [])
    cur_rank = {"value": 0}
    cpu_dev = torch.device("cpu")

    class _FakeTpMnnvl:
        def close(self):
            closed.append(cur_rank["value"])

        def quarantine(self):
            retained.append(cur_rank["value"])

        def __init__(self, mapping, nbytes, *, vote):
            assert vote is expected_vote
            assert vote.pg is mapping.tp_group_pg
            if cur_rank["value"] == 1 and fail_site == "rollback":
                raise mnnvl_mod.MnnvlRollbackError("synthetic rank-1 rollback failure")
            if cur_rank["value"] == 1 and fail_site == "map":
                raise RuntimeError("synthetic rank-1 cuMemMap failure")
            self._nbytes = nbytes

        def as_torch_strided_tensor(self, dtype):
            if cur_rank["value"] == 1 and fail_site == "view":
                raise RuntimeError("synthetic rank-1 MNNVL view failure")
            return torch.empty((8, self._nbytes // 2), dtype=dtype, device="cpu")

    monkeypatch.setattr(mnnvl_mod, "TpMnnvlMemory", _FakeTpMnnvl)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)

    monkeypatch.setattr(dist, "get_rank", lambda group: cur_rank["value"])
    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)
    failure = -1 if fail_site == "rollback" else 0

    from tensorrt_llm._torch.distributed.peer_buffers import _READY, _PeerVote

    def fake_all_reduce(t, op=None, group=None):
        assert op == dist.ReduceOp.MIN
        assert group is mapping.tp_group_pg
        cur_rank["votes"] += 1
        if cur_rank["votes"] == 2:  # Between slot preparation and rollback.
            votes.append(t.item())
            t.fill_(failure)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(Distributed, "get", lambda mapping: SimpleNamespace())
    mapping = SimpleNamespace(is_multi_node=lambda: True, tp_size=8, tp_group_pg=object())

    for rank in range(8):
        cur_rank["value"] = mapping.tp_rank = rank
        cur_rank["votes"] = 0
        match = "synthetic rank-1" if rank == 1 and failure < 0 else "MNNVL"
        expected_vote = _PeerVote.for_tp(mapping)
        with pytest.raises(RuntimeInitError if failure < 0 else op._TepRefused, match=match) as exc:
            op._alloc_symmetric(
                (1, 8, 16), 8, rank, cpu_dev, mapping, expected_vote, op._TepSetup()
            )
        assert isinstance(exc.value, RuntimeInitError) == (failure < 0)
        if rank == 1 and failure == 0:
            assert "synthetic rank-1" in str(exc.value.__cause__)
    assert votes == [_READY, failure] + [_READY] * 6
    owners = [r for r in range(8) if r != 1 or fail_site == "view"]
    assert closed == (owners if failure == 0 else [])
    assert retained == (owners if failure < 0 else [])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "builder, result_type", [("build", "TepFinar"), ("build_tp_sum", "TepTpSum")]
)
@pytest.mark.parametrize("fault", ["config", "constructor", "fence"])
def test_mapped_build_confirms_complete_workspace(monkeypatch, builder, result_type, fault):
    """Use the TP host group through the last fence, even on a single node."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from tensorrt_llm._errors import RuntimeInitError
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.peer_buffers import _UNSAFE

    pg = object()
    mapping = SimpleNamespace(tp_size=WORLD, tp_rank=0, tp_group_pg=pg, is_multi_node=lambda: False)
    monkeypatch.setattr(Distributed, "get", lambda mapping: SimpleNamespace())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: WORLD)
    votes = []

    def reduce(t, op, group):
        assert t.device.type == "cpu" and group is pg and op == dist.ReduceOp.MIN
        votes.append(t.item())

    def gather(dst, src, group):
        assert src.device.type == "cpu" and group is pg
        dst.copy_(src.repeat(WORLD))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    cpu = torch.device("cpu")
    buffer = torch.empty(8, dtype=torch.bfloat16)
    monkeypatch.setattr(torch, "device", lambda *args: cpu)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=148)
    )
    empty = Mock(return_value=buffer)
    monkeypatch.setattr(symm_mem, "empty", empty)
    handle = Mock()
    handle.get_buffer.return_value = buffer
    monkeypatch.setattr(symm_mem, "rendezvous", Mock(return_value=handle))
    monkeypatch.setattr(op, "_compile", Mock())
    retained = []
    monkeypatch.setattr(op, "_retained_targets", retained)
    constructor = Mock(wraps=getattr(op, result_type))
    monkeypatch.setattr(op, result_type, constructor)
    if fault == "constructor":
        constructor.side_effect = torch.OutOfMemoryError
    if fault == "config":
        monkeypatch.setenv("TRTLLM_QWEN4_EXP_TEP_FINAR_CHUNK", "invalid")

    def sync(dev):
        if fault == "fence" and constructor.called:
            raise RuntimeError("failed final fence")

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    with pytest.raises(op._TepRefused if fault == "constructor" else RuntimeInitError) as exc:
        getattr(op, builder)(0, False, mapping=mapping)
    assert votes[-1] == (0 if fault == "constructor" else _UNSAFE)
    if fault == "config":
        assert isinstance(exc.value.__cause__, ValueError)
        empty.assert_not_called()
    elif fault == "constructor":
        assert isinstance(exc.value.__cause__, torch.OutOfMemoryError)
        assert not retained
    else:
        assert "failed final fence" in str(exc.value.__cause__)
        assert retained[0].buffer is buffer


@pytest.mark.cpu_only
@pytest.mark.parametrize("fault", ["fill", "rendezvous"])
def test_tep_setup_retains_partial_buffer_on_interrupt(monkeypatch, fault: str) -> None:
    """Keep the first allocation even when filling or rendezvous never returns."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.distributed._symmetric_memory as symm_mem

    class Holders(list):
        def append(self, item) -> None:
            if self:
                raise MemoryError("no new holder during teardown")
            super().append(item)

    retained = Holders()
    monkeypatch.setattr(op, "_retained_targets", retained)
    buffer = Mock()
    interrupt = KeyboardInterrupt()
    fence = Mock()
    if fault == "fill":
        buffer.view.return_value.fill_.side_effect = interrupt
        fence.side_effect = RuntimeError("fence failed")
    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    monkeypatch.setattr(symm_mem, "empty", lambda *a, **kw: buffer)
    rendezvous = Mock(side_effect=interrupt)
    monkeypatch.setattr(symm_mem, "rendezvous", rendezvous)
    vote = Mock()
    vote.decide.side_effect = lambda status, cause: status
    mapping = SimpleNamespace(is_multi_node=lambda: False)
    with pytest.raises(KeyboardInterrupt) as raised:
        op._alloc_symmetric((1, 4, 16), 4, 0, torch.device("cpu"), mapping, vote, op._TepSetup())
    assert raised.value is interrupt
    assert retained[0].buffer is buffer
    assert vote.decide.call_count == 1
    if fault == "fill":
        assert isinstance(interrupt.__cause__, RuntimeError)
        rendezvous.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fault", ["residency", "mismatch", "malformed", "compile"])
def test_tep_setup_optional_refusal(monkeypatch, fault: str) -> None:
    """Only a clean mapped refusal can bypass the required builder's exception."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from tensorrt_llm._errors import RuntimeInitError
    from tensorrt_llm._torch.distributed.peer_buffers import _PeerVote

    cpu = torch.device("cpu")
    mapping = SimpleNamespace(is_multi_node=lambda: False)
    sm_count = 64 if fault in ("residency", "malformed") else 148
    vote = Mock()

    def agree(fields, error):
        if error is not None:
            raise RuntimeInitError("configuration") from error
        return fault != "mismatch"

    vote.agree.side_effect = agree
    vote.decide.side_effect = lambda status, error: status
    monkeypatch.setattr(_PeerVote, "for_tp", lambda mapping: vote)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch, "device", lambda *a: cpu)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=sm_count),
    )
    monkeypatch.setenv(
        "TRTLLM_QWEN4_EXP_TEP_FINAR_TWOSHOT_MIN_ROWS", "invalid" if fault == "malformed" else "4"
    )
    buffer = torch.empty(8, dtype=torch.bfloat16)
    empty = Mock(return_value=buffer)
    monkeypatch.setattr(symm_mem, "empty", empty)
    handle = SimpleNamespace(get_buffer=lambda *a: buffer)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda *a, **kw: handle)
    monkeypatch.setattr(op, "_compile", Mock(side_effect=MemoryError("compile")))
    monkeypatch.setattr(op, "_retained_targets", [])
    monkeypatch.setattr(op, "_TepRefused", Mock(side_effect=MemoryError("exception allocation")))
    monkeypatch.setattr(op.logger, "warning", Mock(side_effect=MemoryError("log")))
    setup = op._TepSetup(optional=True)
    if fault == "malformed":
        with pytest.raises(RuntimeInitError) as raised:
            op.build_tp_sum(0, False, mapping=mapping, setup=setup)
        assert isinstance(raised.value.__cause__, ValueError)
    else:
        assert op.build_tp_sum(0, False, mapping=mapping, setup=setup) is None
    vote.agree.assert_called_once()
    assert not op._retained_targets
    if fault == "compile":
        assert vote.decide.call_count == 3
    else:
        empty.assert_not_called()
    if fault == "residency":
        with pytest.raises(RuntimeInitError) as raised:
            op.build(0, False, mapping=mapping)
        assert "insufficient SMs" in str(raised.value.__cause__)
