# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP MoE round trip's transport switch (`DP_MOE_COMM_ENV`).

`nccl` (the default) keeps the all-gather / reduce-scatter pair; `lamport` and `lamport_step` send
every round trip the Lamport transport `takes` through `dep_lamport_round_trip` and every other one
through NCCL, the same branch on every rank. The build serves dep4 (symmetric memory) and dep8
(`PeerBuffers`), and agrees on a failure across the group; `lamport_step`'s launch indices are
counted by `LamportSteps` over regions the shell's forward opens. The collectives are recorders;
no kernel runs.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "nccl"),
        ("", "nccl"),
        ("NCCL", "nccl"),
        (" lamport ", "lamport"),
        ("Lamport_Step", "lamport_step"),
    ],
)
def test_switch_values(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(M.DP_MOE_COMM_ENV, raising=False)
    else:
        monkeypatch.setenv(M.DP_MOE_COMM_ENV, value)
    assert M._dp_moe_comm() == expected


def test_switch_refuses_another_value(monkeypatch):
    monkeypatch.setenv(M.DP_MOE_COMM_ENV, "nvls")
    with pytest.raises(ValueError, match="one of nccl, lamport, lamport_step"):
        M._dp_moe_comm()


def _trip(max_rows: int, hidden: int = 8):
    """A transport of up to `max_rows` rows a rank at `hidden`, with no buffers or launches:
    the real `DepRoundTrip`, so its own eligibility check (`takes`: rows, bf16, width) runs."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import dep_lamport_round_trip

    return dep_lamport_round_trip.DepRoundTrip(
        hidden=hidden,
        max_rows=max_rows,
        rank=0,
        world=4,
        buffer=None,
        peer_buffers=[],
        state=None,
        gather_fn=None,
        reduce_fn=None,
    )


def _round_trip(monkeypatch, comm: str, max_rows: int = 4):
    calls = []
    monkeypatch.setenv(M.DP_MOE_COMM_ENV, comm)
    monkeypatch.setattr(
        M, "allgather", lambda x, *a: calls.append(("nccl gather", x.shape[0])) or x.repeat(4, 1)
    )
    monkeypatch.setattr(
        M,
        "reducescatter",
        lambda x, *a: calls.append(("nccl reduce", x.shape[0])) or x[: x.shape[0] // 4],
    )

    def lamport(x, trip, reduce, release=False):
        assert not release  # no router front
        calls.append(("lamport reduce" if reduce else "lamport gather", x.shape[0]))
        return x[: x.shape[0] // 4] if reduce else x.repeat(4, 1)

    monkeypatch.setattr(M, "dep_lamport_round_trip", lamport)
    core = SimpleNamespace(
        dp_size=4,
        dp_group=[0, 1, 2, 3],
        mapping=SimpleNamespace(tp_group_pg=None),
        _dp_lamport=lambda group: _trip(max_rows),
    )
    return M.Qwen4ExpDefaultModelingV2._expert_sum_op(core), calls


@pytest.mark.parametrize(
    "comm, rows, pad, dtype, expected",
    [
        ("nccl", 3, 1, torch.bfloat16, [("nccl gather", 4), ("nccl reduce", 16)]),
        ("lamport", 3, 1, torch.bfloat16, [("lamport gather", 4), ("lamport reduce", 16)]),
        ("lamport_step", 3, 1, torch.bfloat16, [("lamport gather", 4), ("lamport reduce", 16)]),
        # past the transport's rows
        ("lamport", 5, 0, torch.bfloat16, [("nccl gather", 5), ("nccl reduce", 20)]),
        # the same shape in fp32: the transport carries bf16 only
        ("lamport", 3, 1, torch.float32, [("nccl gather", 4), ("nccl reduce", 16)]),
    ],
)
def test_round_trip_transport(monkeypatch, comm, rows, pad, dtype, expected):
    expert_sum, calls = _round_trip(monkeypatch, comm)
    x = torch.arange(rows * 8, dtype=dtype).reshape(rows, 8)
    out = expert_sum(lambda gathered: gathered, x, pad)
    assert calls == expected
    assert out.shape == x.shape and torch.equal(out, x)


# ------------------------------------------------------------------ the build (`_dp_lamport`)


def _core(monkeypatch, world: int, capability=(10, 3), comm="lamport_step"):
    monkeypatch.setenv(M.DP_MOE_COMM_ENV, comm)
    monkeypatch.setattr(M.torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.setattr(M.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(M.torch.cuda, "synchronize", lambda *a: None)
    core = SimpleNamespace(
        dp_size=world,
        dp_rank=1,
        hidden=8,
        max_num_tokens=16,
        mapping=SimpleNamespace(world_size=world),
        _lamport_trip=None,
        _lamport_steps=None,
    )
    for name in ("_dp_lamport_symmetric", "_dp_lamport_peers"):
        setattr(core, name, getattr(M.Qwen4ExpDefaultModelingV2, name).__get__(core))
    return core


@pytest.mark.parametrize(
    "world, capability", [(2, (10, 3)), (16, (10, 3)), (4, (10, 7)), (8, (10, 0))]
)
def test_build_refuses_another_layout(monkeypatch, world, capability):
    core = _core(monkeypatch, world, capability)
    with pytest.raises(ValueError, match="dep4 or dep8 worker on SM103"):
        M.Qwen4ExpDefaultModelingV2._dp_lamport(core, list(range(world)))


def test_layouts():
    assert M._LAMPORT_LAYOUTS[4] == "dep4" and M._LAMPORT_LAYOUTS[8] == "dep8"


class _Peers:
    peer_ptrs = [0x1000 * (r + 1) for r in range(8)]


class _Dist:
    """`Distributed.get(mapping)` with the other ranks' errors."""

    def __init__(self, others):
        self.others = others

    def tp_allgather(self, value):
        return [value] + list(self.others)


def _peers_path(monkeypatch, create, others=("",) * 7, build_error=None):
    from tensorrt_llm._torch.distributed import communicator, peer_buffers

    built = []
    monkeypatch.setattr(peer_buffers.PeerBuffers, "create", classmethod(lambda cls, m, n: create))
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda m: _Dist(others)))
    monkeypatch.setattr(M, "dep_lamport_buffers_from_pointers", lambda ptrs, *a: list(ptrs))

    def build_on(hidden, rows, rank, world, buffers, steps=None, keepalive=None):
        if build_error is not None:
            raise build_error
        trip = SimpleNamespace(max_rows=rows, buffers=buffers, steps=steps, keepalive=keepalive)
        built.append((rank, world, trip))
        return trip

    monkeypatch.setattr(M, "dep_lamport_build_on", build_on)
    return built


@pytest.mark.parametrize("comm", ["lamport", "lamport_step"])
def test_dep8_builds_on_peer_buffers(monkeypatch, comm):
    core = _core(monkeypatch, 8, comm=comm)
    peers = _Peers()
    built = _peers_path(monkeypatch, peers)
    trip = M.Qwen4ExpDefaultModelingV2._dp_lamport(core, list(range(8)))
    assert built == [(1, 8, trip)] and trip.keepalive is peers
    assert trip.buffers == peers.peer_ptrs
    assert (core._lamport_steps is not None) == (comm == "lamport_step")
    assert trip.steps is core._lamport_steps
    # Once a load: a second build returns the same workspace and allocates nothing.
    assert M.Qwen4ExpDefaultModelingV2._dp_lamport(core, list(range(8))) is trip
    assert len(built) == 1


def test_dep8_without_peer_memory_raises(monkeypatch):
    core = _core(monkeypatch, 8)
    _peers_path(monkeypatch, None)
    with pytest.raises(RuntimeError, match="no peer memory"):
        M.Qwen4ExpDefaultModelingV2._dp_lamport(core, list(range(8)))


@pytest.mark.parametrize("mine", [None, RuntimeError("compile failed")])
def test_dep8_build_failure_raises_on_every_rank(monkeypatch, mine):
    """One rank's failure (this one's, or another rank's reported through the gather) raises
    here too, instead of leaving the others polling."""
    core = _core(monkeypatch, 8)
    others = ("",) * 6 + (("" if mine else "RuntimeError: rank 7 failed"),)
    _peers_path(monkeypatch, _Peers(), others=others, build_error=mine)
    with pytest.raises(RuntimeError, match="failed on 1 rank"):
        M.Qwen4ExpDefaultModelingV2._dp_lamport(core, list(range(8)))
    assert core._lamport_trip is None


# ------------------------------------------------------------------ `lamport_step` regions


class _StepTrip:
    """A host-index workspace whose launches and advances are recorded."""

    def __init__(self, log, name):
        self.log, self.name = log, name
        self.state = object()

    def advance(self, n, stream):
        self.log.append(("advance", self.name, n % 3))


def test_steps_count_per_workspace_and_advance_at_the_outermost_end():
    log = []
    steps = M.LamportSteps()
    a, b = _StepTrip(log, "a"), _StepTrip(log, "b")
    with steps.region():
        assert [steps.next(a, "s") for _ in range(2)] == [0, 1]
        with steps.region():  # nested: counts into the outermost
            assert steps.next(a, "s") == 2 and steps.next(b, "s") == 0
        assert log == []
        assert steps.next(a, "s") == 3
    # a: 4 launches -> advance by 1; b: 1 launch -> by 1.
    assert log == [("advance", "a", 1), ("advance", "b", 1)]
    log.clear()
    with steps.region():
        for _ in range(3):
            steps.next(a, "s")
    assert log == []  # a multiple of 3 needs no advance
    assert steps.next(a, "s") is None  # outside any region


def test_steps_region_that_raises_in_capture_advances_nothing(monkeypatch):
    log = []
    steps = M.LamportSteps()
    a = _StepTrip(log, "a")
    monkeypatch.setattr(M.torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(KeyError):
        with steps.region():
            steps.next(a, "s")
            raise KeyError("capture failed")
    assert log == [] and steps.depth == 0
    monkeypatch.setattr(M.torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(KeyError):
        with steps.region():
            steps.next(a, "s")
            raise KeyError("eager step failed")
    assert log == [("advance", "a", 1)]  # what ran eagerly keeps the slots in step


def test_launch_outside_a_region_advances_by_one(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_lamport_round_trip as op,
    )

    launches = []
    monkeypatch.setattr(op, "_raw_stream", lambda index: "stream")
    steps = op.LamportSteps()
    trip = op.DepRoundTrip(
        hidden=8,
        max_rows=4,
        rank=0,
        world=4,
        buffer=None,
        peer_buffers=[],
        state=torch.zeros(6, dtype=torch.int32),
        gather_fn=lambda x, out, peers, state, index, stream: launches.append(("gather", index)),
        reduce_fn=lambda y, out, peers, state, index, stream: launches.append(("reduce", index)),
        steps=steps,
        advance_fn=lambda state, n, stream: launches.append(("advance", n)),
    )
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    trip.gather(x)
    assert launches == [("gather", 0), ("advance", 1)]
    launches.clear()
    with steps.region():
        trip.gather(x)
        trip.reduce_scatter(torch.zeros(8, 8, dtype=torch.bfloat16))
    assert launches == [("gather", 0), ("reduce", 1), ("advance", 2)]


@pytest.mark.parametrize("comm", ["lamport", "lamport_step"])
def test_shell_step_is_one_region(comm):
    """With `lamport_step` the shell's whole step runs inside one region of the core's registry."""
    seen = []
    steps = M.LamportSteps() if comm == "lamport_step" else None

    def step(*args, **kwargs):
        seen.append((steps.depth if steps is not None else None, args, kwargs))
        return "out"

    shell = SimpleNamespace(model=SimpleNamespace(_lamport_steps=steps), _step=step)
    out = M.ModelingV2Qwen38FlashNextNvfp4Sm10xDefault.forward(shell, "md", spec_metadata="sm")
    assert out == "out"
    [(depth, args, kwargs)] = seen
    assert depth == (1 if steps is not None else None) and kwargs == {}
    # `_step(attn_metadata, input_ids, position_ids, inputs_embeds, return_context_logits,
    # spec_metadata, lora_params)`: the speculative metadata reaches the step.
    assert args[0] == "md" and args[5] == "sm"


def test_dep32_fusion_requires_two_kernels(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_combine_fold as fold,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_dispatch_fused as dispatch,
    )

    monkeypatch.setattr(M._dep_a2a_config, "COMM_2K", False)
    assert fold.supported(2560, 4, 10, 16)
    assert not fold.supported(2560, 4, 10, 32)
    with pytest.raises(ValueError, match="COMM_2K"):
        fold.build(None, 0, 32, 2560, 10, 4, False)
    with pytest.raises(ValueError, match="COMM_2K"):
        dispatch.build(None, 0, 32, 2560, 512, 10)

    monkeypatch.setattr(M._dep_a2a_config, "COMM_2K", True)
    assert fold.supported(2560, 4, 10, 32)
    assert M._dep_a2a_config.use_two_kernels(32, 1)
    assert not M._dep_a2a_config.use_two_kernels(16, 1)


def test_dep_a2a_dispatch_fused_poller_timeout_and_dep16_48row_no_zc(monkeypatch):
    """Every `poller(...)` call in `dep_a2a_dispatch_fused.py` forwards `timeout_cycles`
    (matching the 3/7/15-peer `_poll_all_*` arity), and with zero-copy disabled the 48-row DEP16
    bucket installs in `fused_disp_bufs` and takes `fused_disp.run_fused` during graph capture."""
    import ast
    from pathlib import Path

    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_dispatch_fused as disp_mod,
    )

    src = Path(disp_mod.__file__).read_text()
    tree = ast.parse(src)
    poller_calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "poller"
    ]
    assert len(poller_calls) == 3, f"expected 3 poller() call sites, found {len(poller_calls)}"
    for call in poller_calls:
        assert len(call.args) == 4, (call.lineno, len(call.args))
        last = call.args[-1]
        assert isinstance(last, ast.Name) and last.id == "timeout_cycles", (
            f"poller() at line {call.lineno} missing timeout_cycles"
        )

    # Verify DEP16 48-row bucket routes through fused_disp (not ordinary dispatch) with ZC off.
    fused_calls = []
    ordinary_calls = []

    class _FakeFusedDisp:
        def run_fused(self, logits, x, gscale, padded, rxq, rxsf, rids, rwts, **kw):
            fused_calls.append((padded, kw.get("zc_par")))
            return rxq, rxsf, rids, rwts

    class _FakeComm:
        def dispatch(self, *a, **kw):
            ordinary_calls.append(a)
            raise AssertionError("should not fall back to ordinary dispatch")

    class _FakeFold:
        def run(self, *a, **kw):
            return torch.zeros((48, 8), dtype=torch.bfloat16)

    monkeypatch.setattr(disp_mod, "_DISP2K_ZC", False)
    monkeypatch.setattr(M._dep_a2a_config, "COMM_2K", True)
    monkeypatch.setattr(M, "_DISP2K_INLINE_PASS1", False)
    monkeypatch.setattr(M, "_FUSED_ROUTER_SHARED", False)
    monkeypatch.setattr(M, "_dp_a2a_fold_forms", lambda *a, **kw: frozenset({"fin"}))
    monkeypatch.setattr(
        M, "_dp_a2a_router", lambda core, x, L: torch.zeros((x.shape[0], 512), dtype=torch.bfloat16)
    )
    monkeypatch.setattr(
        M,
        "_dp_a2a_routed_front",
        lambda core, a2a, L, padded, gx, gsf, gid, gw, out, **kw: "unfin",
    )

    a2a = SimpleNamespace(
        comm=_FakeComm(),
        fold=_FakeFold(),
        fused_disp=_FakeFusedDisp(),
        fused_disp_bufs={
            48: (
                torch.zeros((768, 4), dtype=torch.uint8),
                torch.zeros((768, 1), dtype=torch.uint8),
                torch.zeros((768, 10), dtype=torch.int32),
                torch.zeros((768, 10), dtype=torch.bfloat16),
            )
        },
        rs_gug_w=None,
    )
    core = SimpleNamespace(
        dp_size=16,
        dp_rank=0,
        num_experts=512,
        eps=1e-6,
        _eplb544_luts=None,
        _decode=SimpleNamespace(_layers=[]),
    )
    L = SimpleNamespace(router=torch.zeros((512, 8)), moe_gscale=torch.ones(1))
    x = torch.zeros((48, 8), dtype=torch.bfloat16)
    out = M._dp_a2a_routed(core, a2a, x, L, 0, None, None)
    assert out.shape == (48, 8)
    assert fused_calls == [(48, 0)]
    assert ordinary_calls == []


def _run_two_ranks(run):
    """Give each rank the actual values from both participants in each collective."""
    barrier = Barrier(2, timeout=10)
    votes = [None, None]

    class _Rank:
        def __init__(self, rank):
            self.rank = rank

        def tp_allgather(self, value):
            votes[self.rank] = value
            barrier.wait()
            gathered = list(votes)
            barrier.wait()
            return gathered

    with ThreadPoolExecutor(max_workers=2) as executor:
        ranks = [executor.submit(run, _Rank(rank)) for rank in range(2)]
        for rank in ranks:
            rank.result()


@pytest.mark.parametrize(
    "want,remote,enabled,dispatch",
    [
        ({"inject"}, {}, True, False),
        ({"fin", "inject"}, {"fin": "veto"}, True, False),
        ({"fin", "inject"}, {}, False, False),
        ({"fin", "inject"}, {}, True, True),
    ],
)
def test_fused_dispatch_requires_certified_fin(want, remote, enabled, dispatch):
    a2a, fold = SimpleNamespace(), object()
    local = dict.fromkeys(want, "")
    every = [([local], True), ([{**local, **remote}], enabled)]
    assert M._dp_install_folds(a2a, fold, [32], want, every, []) is dispatch
    assert a2a.fold is fold
    assert a2a.fold_rows == {32: want - remote.keys()}


@pytest.mark.parametrize("fault", ["prepare", "layout", "requested", "env", "copy", "cancel"])
def test_fused_dispatch_agrees_before_allocation_and_fallback(monkeypatch, fault):
    from unittest.mock import Mock

    from tensorrt_llm._torch.distributed import mnnvl_memory as mm
    from tensorrt_llm._torch.distributed.peer_buffers import _PeerVote
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_dispatch_fused as op,
    )

    def build(comm, rank, *args, prepare_only, **kwargs):
        assert prepare_only
        if fault == "prepare" and rank:
            raise MemoryError
        return SimpleNamespace(
            world=2,
            hidden=128,
            num_experts=4,
            topk=2,
            ws_stride=128 + int(fault == "layout" and rank),
            pay_off=0,
            sf_off=16,
            wt_off=32,
            ids_off=48,
            ids_set=16,
            state_off=64,
            tgt_off=80,
            zc_set=64 if fault == "env" and rank else 0,
        )

    monkeypatch.setattr(op, "build", build)
    monkeypatch.setattr(op, "_DISP2K_ZC", fault == "requested")
    monkeypatch.setattr(M, "get_env_enable_pdl", lambda: False)
    allocations = Mock()
    monkeypatch.setattr(mm, "MnnvlMemory", allocations)

    def run(dist):
        def reduce(send, recv, *, op):
            recv[0] = min(dist.tp_allgather(recv[0]))

        def gather(send, recv):
            recv[:] = dist.tp_allgather(send)

        vote = _PeerVote(
            SimpleNamespace(
                Get_rank=lambda: dist.rank, Get_size=lambda: 2, Allreduce=reduce, Allgather=gather
            )
        )
        core = SimpleNamespace(dp_rank=dist.rank, dp_size=2, hidden=128, num_experts=4, topk=2)
        comm = SimpleNamespace(mapping=dist.rank)
        disp = M._dp_prepare_dispatch(core, comm, vote)
        assert (disp is not None) == (fault in ("copy", "cancel"))
        if fault == "cancel":
            with pytest.raises(KeyboardInterrupt if dist.rank else mm.RuntimeInitError):
                M._dp_dispatch_ready(vote, KeyboardInterrupt() if dist.rank else None)
        if fault == "copy":
            assert not M._dp_dispatch_ready(vote, MemoryError() if dist.rank else None)

    _run_two_ranks(run)
    allocations.assert_not_called()


def test_fold_preparation_failure_skips_dispatch_on_both_ranks(monkeypatch):
    def quantize(x, rank, *args):
        if rank == 1:
            raise RuntimeError("quantization failed")
        return x, torch.zeros((x.shape[0], x.shape[1] // M._SF_VEC), dtype=torch.uint8)

    monkeypatch.setattr(M, "fp4_quantize", quantize)
    monkeypatch.setattr(M, "renorm_moe_routing_op", lambda logits, **kw: (logits.int(), logits))

    def check_rank(dist):
        core = SimpleNamespace(
            _decode=SimpleNamespace(_layers=[SimpleNamespace(moe_gscale=dist.rank)]),
            hidden=128,
            hc_count=4,
            topk=2,
            num_experts=2,
            dp_rank=dist.rank,
            dp_size=2,
        )
        comm = SimpleNamespace(dispatch=lambda *args: pytest.fail("dispatch after a failed vote"))
        errors = M._dp_a2a_fold_check(
            core,
            SimpleNamespace(comm=comm),
            None,
            4,
            {"fin", "inject"},
            torch.Generator(),
            "cpu",
            dist,
        )
        assert errors == dict.fromkeys(("fin", "inject"), "RuntimeError: quantization failed")

    _run_two_ranks(check_rank)


@pytest.mark.parametrize("in_place", [True, False], ids=["in_place_abort", "dual_copy_fallback"])
def test_fc12_preload_failure_is_handled_across_ranks(monkeypatch, in_place):
    """Fail rank 1 after one layer was repacked and exercise the real build's shared decision."""
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_combine_fold as fold,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import fc12_bridge as fb

    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: mapping.dist))
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12", "1")
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_MAX_M", "256")
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_INPLACE", "1" if in_place else "0")
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_DUAL_COPY", "0" if in_place else "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    # The synthetic kernel checks succeed on both ranks. The real preload below fails.
    monkeypatch.setattr(M, "_load_fc12_bridge", lambda: fb)
    monkeypatch.setattr(M, "renorm_moe_routing_op", lambda logits, **kw: (logits.int(), logits))
    monkeypatch.setattr(M, "_eplb544_map_ids", lambda core, layer, ids, **kw: ids)
    monkeypatch.setattr(
        M,
        "fp4_quantize",
        lambda x, *args: (x, torch.zeros((x.shape[0], x.shape[1] // M._SF_VEC), dtype=torch.uint8)),
    )
    monkeypatch.setattr(
        M, "_dp_a2a_routed_front", lambda *args: SimpleNamespace(g2=None, w=None, e2p=None)
    )
    monkeypatch.setattr(fold, "finalize_reference", lambda *args: torch.ones(1))
    monkeypatch.setattr(
        fb,
        "_get_runner",
        lambda *args, **kw: SimpleNamespace(ensure_workspace=lambda *a, **k: None),
    )

    def repack(core, layer, hidden, in_place):
        if core.dp_rank == 1 and layer is core._decode._layers[1]:
            raise RuntimeError("OOM on layer 1")
        if in_place:
            layer.fc1_w.fill_(99)
        else:
            core._fc12_repacked = {id(layer): layer.fc1_w.clone()}
        return layer.fc1_w, layer.fc1_s

    monkeypatch.setattr(fb, "_repack_layer_fc1", repack)

    def build_rank(dist):
        layers = [
            SimpleNamespace(
                fc1_w=torch.full((2, 128, 8), 10 + i, dtype=torch.uint8),
                fc1_s=torch.full((2, 128, 1), 20 + i, dtype=torch.uint8),
                moe_gscale=None,
            )
            for i in range(2)
        ]
        core = SimpleNamespace(
            hidden=128,
            local_experts=2,
            topk=2,
            dp_size=2,
            dp_rank=dist.rank,
            max_verify_rows=4,
            num_experts=4,
            mapping=SimpleNamespace(rank=dist.rank, dist=dist),
            model_config=SimpleNamespace(cuda_graph_batch_sizes=[16]),
            _decode=SimpleNamespace(_layers=layers),
        )
        state = SimpleNamespace(tactics={128: (128,)}, views={128: [(None, None, torch.empty(1))]})
        a2a = SimpleNamespace(routed={128}, states={128: state}, fold_rows={64: {"fin"}})
        notes = []
        if in_place:
            with pytest.raises(RuntimeError, match="in-place preload failed across ranks:.*OOM"):
                M._dp_a2a_fc12_build(core, a2a, torch.device("cpu"), notes)
            assert int(layers[0].fc1_w[0, 0, 0]) == 99
        else:
            M._dp_a2a_fc12_build(core, a2a, torch.device("cpu"), notes)
            assert notes == ["DEP_FUSED_FC12 preload failed: RuntimeError: OOM on layer 1"]
            assert core._fc12_repacked == {}
            assert [int(layer.fc1_w[0, 0, 0]) for layer in layers] == [10, 11]
        assert not core._fc12_ready

    _run_two_ranks(build_rank)


def test_fc12_preload_sizes_dep16_n256_and_dep8_moe_sort_fallback_for_capture(monkeypatch):
    """Preload sizes every execution `(mma_n, tile)` runner across both routed buckets and
    fallback `moe_sort` graph buckets so capture never hits the workspace-cap assertion:
    - DEP16 MTP-3 batch 24 (`g=1536`, `MAX_M=2048`): `mma_n=256` runner sized to 19,328 rows.
    - DEP8 MTP-3 batches [16, 31] (`g=992` fallback `moe_sort`): `mma_n=128` sized to 18,048 rows."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import fc12_bridge as fb

    monkeypatch.delenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_N", raising=False)
    monkeypatch.setattr(fb, "_FC12_N_ENV", "")
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 1. DEP16: MTP-3 (4 rows/req), batch 24 -> g = 1536, local_experts = 32, topk = 10 -> 151 tiles = 19,328 rows.
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_MAX_M", "2048")
    assert fb.select_fc12_mma_n(1536) == 256
    assert fb.fc12_padded_rows(1536, local_experts=32, topk=10, tile=128) == 19328
    caps_dep16 = fb.fc12_runner_workspace_caps(
        [128, 512, 1024, 1536], local_experts=32, topk=10, tile=128
    )
    assert caps_dep16 == {128: 16384, 256: 19328}

    # 2. DEP8: MTP-3 (4 rows/req), batches [16, 31] -> g=512 (routed) and g=992 (fallback moe_sort
    #    since (992*10)%256 != 0), local_experts = 64, topk = 10 -> 141 tiles = 18,048 rows.
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_MAX_M", "1024")
    assert (992 * 10) % 256 != 0
    assert fb.select_fc12_mma_n(992) == 128
    assert fb.fc12_padded_rows(992, local_experts=64, topk=10, tile=128) == 18048
    caps_dep8 = fb.fc12_runner_workspace_caps([512, 992], local_experts=64, topk=10, tile=128)
    assert caps_dep8 == {128: 18048}

    # Verify preload_core_fc12 sizes and compiles both runners and allows capture at full max_m.
    recorded: dict[int, SimpleNamespace] = {}

    def _fake_get_runner(core, dev, mma_n=128, tile=128):
        r = recorded.get(mma_n)
        if r is None:
            r = SimpleNamespace(
                _ws_cap=0,
                compiled=False,
                ensure_workspace=lambda cap, inter, h, d, num_layers=64, _m=mma_n: setattr(
                    recorded[_m], "_ws_cap", max(recorded[_m]._ws_cap, cap)
                ),
                ensure_compiled=lambda c, l0, inter, d, _m=mma_n: setattr(
                    recorded[_m], "compiled", True
                ),
            )
            recorded[mma_n] = r
        return r

    monkeypatch.setattr(fb, "_get_runner", _fake_get_runner)
    monkeypatch.setattr(
        fb, "_repack_layer_fc1", lambda c, layer, h, in_place: (layer.fc1_w, layer.fc1_s)
    )
    L0 = SimpleNamespace(
        fc1_w=torch.zeros((32, 128, 8), dtype=torch.uint8),
        fc1_s=torch.zeros((32, 128, 1), dtype=torch.uint8),
    )
    core = SimpleNamespace(hidden=2560, _decode=SimpleNamespace(_layers=[L0]))
    assert fb.preload_core_fc12(core, max_g_served=1536, in_place=True, runner_max_m=caps_dep16)
    assert recorded[128]._ws_cap == 16384 and recorded[128].compiled
    assert recorded[256]._ws_cap == 19328 and recorded[256].compiled
    # Capture check: 19,328 <= ws_cap(256) and 18,048 <= ws_cap(128) after DEP8 preload.
    assert 19328 <= recorded[256]._ws_cap
    recorded.clear()
    assert fb.preload_core_fc12(core, max_g_served=992, in_place=True, runner_max_m=caps_dep8)
    assert recorded[128]._ws_cap == 18048 and recorded[128].compiled
    assert 18048 <= recorded[128]._ws_cap


def test_cute_dsl_nvfp4_grouped_gemm_op_selects_k2_on_sm103_and_falls_back(monkeypatch):
    """`cute_dsl_nvfp4_grouped_gemm` encapsulates the SM103 K2 kernel and tactic selection behind
    the OpWrapper contract, falling back to the stock op on non-SM103 GPUs."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        cute_dsl_nvfp4_grouped_gemm as fc2_mod,
    )

    k2_calls = []
    stock_calls = []

    class _FakeK2:
        def get_tuning_config(self):
            return "cfg"

        def __call__(self, inputs, tactic=None):
            k2_calls.append(tactic)
            return "k2_out"

    monkeypatch.setattr(fc2_mod, "_k2_runner", lambda *a, **kw: _FakeK2())
    monkeypatch.setattr(
        AutoTuner,
        "get",
        classmethod(
            lambda cls: SimpleNamespace(
                choose_one=lambda name, runners, cfg, inp: (runners[0], ((128, 128), (1, 2)))
            )
        ),
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "cute_dsl_nvfp4_grouped_gemm_blackwell",
        lambda **kw: stock_calls.append(kw) or "stock_out",
    )

    t = torch.zeros(1)
    common = dict(
        input=t,
        weight=t,
        input_scale=t,
        weight_scale=t,
        alpha=t,
        tile_idx_to_group_idx=t,
        num_non_exiting_tiles=t,
        num_experts=512,
        top_k=10,
        num_local_experts=512,
        local_expert_offset=0,
        tile_size=128,
        output_dtype=torch.bfloat16,
        scaling_vector_size=16,
    )

    # SM103 auto-tuned and explicit-tactic calls both route through K2.
    monkeypatch.setattr(fc2_mod, "_use_k2", lambda _dev: True)
    assert fc2_mod.cute_dsl_nvfp4_grouped_gemm(**common) == "k2_out"
    assert fc2_mod.cute_dsl_nvfp4_grouped_gemm(**common, tactic=((128, 256), (1, 1))) == "k2_out"
    assert k2_calls == [((128, 128), (1, 2)), ((128, 256), (1, 1))]
    assert stock_calls == []

    # Non-SM103 falls back to stock op.
    monkeypatch.setattr(fc2_mod, "_use_k2", lambda _dev: False)
    assert fc2_mod.cute_dsl_nvfp4_grouped_gemm(**common) == "stock_out"
    assert len(stock_calls) == 1


def test_fused_dispatch_zero_copy_preparation_defers_allocation(monkeypatch):
    from unittest.mock import Mock

    from tensorrt_llm._torch.distributed import mnnvl_memory
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_dispatch_fused as op,
    )
    from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_one_sided

    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DISP2K_ZC", "1")
    monkeypatch.setattr(op._dep_a2a_config, "COMM_2K", True)
    allocate = Mock()
    monkeypatch.setattr(mnnvl_memory, "MnnvlMemory", allocate)
    indices = SimpleNamespace(
        MOE_A2A_SENTINEL_MAX_NUM_TOKENS_INDEX=0,
        MOE_A2A_SENTINEL_PAYLOAD_FORMAT_INDEX=1,
        MOE_A2A_SENTINEL_FORMAT_NVFP4=1,
        MOE_A2A_SENTINEL_HIDDEN_SIZE_INDEX=2,
        MOE_A2A_TOP_K_INDEX=3,
        MOE_A2A_SENTINEL_LANDING_OFFSET_INDEX=4,
        MOE_A2A_SENTINEL_COMBINE_LANDING_OFFSET_INDEX=5,
        MOE_A2A_SENTINEL_STATE_OFFSET_INDEX=6,
        MOE_A2A_TOPK_TARGET_RANKS_OFFSET_INDEX=7,
    )
    monkeypatch.setattr(nvlink_one_sided, "_tllm_internal", SimpleNamespace(thop=indices))
    # 32 rows with 256 hidden columns. The three top-k landing spans
    # occupy 512 bytes each, but zero-copy weights need only 256 bytes.
    comm = SimpleNamespace(
        workspace=torch.empty((4, 8192), dtype=torch.uint8),
        moe_a2a_metainfo=[8, 1, 256, 4, 0, 6144, 0, 0],
    )
    layout = op.build(comm, 0, 4, 256, 8, 4, prepare_only=True)
    assert (layout.zc_pay_sz, layout.zc_sf_sz, layout.zc_wt_sz) == (4096, 512, 256)
    assert layout.zc_set == 4864
    assert layout.zc_mem is None and layout.zc_ws is None
    allocate.assert_not_called()
