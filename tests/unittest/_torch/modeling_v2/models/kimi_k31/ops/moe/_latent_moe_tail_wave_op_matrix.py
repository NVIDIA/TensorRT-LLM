# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the one-kernel Kimi K3.1 MoE tail (``wave=True``) and the routed experts that publish into it.

The cells are world 8 over two GB300 trays (helix8: MoE TP 8, SM103). Run one srun task per rank, as
``comm/_mnnvl_allreduce_op_matrix.py`` does. Each task runs

    MASTER_ADDR=<first node> MASTER_PORT=<port> \\
        python _latent_moe_tail_wave_op_matrix.py --srun

under ``srun --ntasks=8 --ntasks-per-node=4 --kill-on-bad-exit=1``. The ranks rendezvous through
torch.distributed with MPI disabled, so the tail sets up its workspace on the mapping's TP process group.

CI runs it as ``test_e2e.py::test_k31_latent_moe_tail_wave``, which sets RANK, WORLD_SIZE and LOCAL_RANK for
each child.

Not a pytest module: the checks are one ordered sequence in one job, and every rank must make the same
sequence of tail calls. Rank 0 prints the measured deviation of each call as ``[measure]`` lines.
"""

import functools
import os
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[4]))  # tests/unittest/_torch/modeling_v2: _validating
sys.path.insert(0, str(_HERE.parents[4] / "comm"))  # _rank_job
sys.path.insert(0, str(_HERE.parents[1]))  # kimi_k31: _k31_utils
import _rank_job  # noqa: E402

GPUS_PER_NODE = 4
"""A GB300 tray. The mapping needs it to see that the group spans two nodes."""

HIDDEN, LATENT, TOP_K = 7168, 3584, 16
LOCAL, INTER, NUM_EXPERTS = 896, 384, 896
"""helix8's MoE TP 8 x EP 1: every rank holds a 384-wide slice of all 896 experts."""

# The band of ``test_modeling_v2_latent_moe_tail.py`` (the same kernels' rounding order).
ELEMENT_ULP, RMS_ULP = 3.0, 0.5

RANK, WORLD = 0, 1
tail_ops = experts_op = bf16_deviation = validating = None


def _measure(name: str, out: torch.Tensor, ref: torch.Tensor) -> None:
    element, rms = bf16_deviation(out, ref)
    if RANK == 0:
        print(f"[measure] {name}: {element:.2f} ulp element, {rms:.3f} ulp RMS", flush=True)
    assert element <= ELEMENT_ULP and rms <= RMS_ULP, (name, element, rms)


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    parts = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(parts, t.contiguous())
    return parts


@functools.cache
def _weights():
    """This rank's random MXFP4 slice of the experts (the fc12 test's construction, seeded per rank)."""
    g = torch.Generator(device="cuda").manual_seed(31 + RANK)

    def u8(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=g, device="cuda", dtype=torch.uint8)

    return (
        u8(0, 256, LOCAL, 2 * INTER, LATENT // 2),
        u8(118, 124, LOCAL, 2 * INTER, LATENT // 32),
        u8(0, 256, LOCAL, LATENT, INTER // 2),
        u8(118, 124, LOCAL, LATENT, INTER // 32),
    )


@functools.cache
def _norm_weights():
    g = torch.Generator(device="cuda").manual_seed(7)
    rms = (1 + 0.1 * torch.randn(LATENT, generator=g, device="cuda")).to(torch.bfloat16)
    up = (torch.randn(HIDDEN, LATENT, generator=g, device="cuda") * LATENT**-0.5).to(torch.bfloat16)
    return rms, up


def _step(rows: int, seed: int) -> dict:
    """One decode step, the same on every rank: the MXFP8 rows, the top-16 routing and this rank's shared
    partial."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.rand(rows, NUM_EXPERTS, generator=g).argsort(dim=1)[:, :TOP_K].to(torch.int32)
    w = torch.rand(rows, TOP_K, generator=g) + 0.5
    w = (w / w.sum(1, keepdim=True)).to(torch.bfloat16)
    x = (torch.randn(rows, LATENT, generator=g) * 2).to(torch.float8_e4m3fn)
    x_sf = torch.randint(124, 130, (rows, LATENT // 32), generator=g, dtype=torch.uint8)
    gr = torch.Generator().manual_seed(seed * 131 + RANK)
    shared = (torch.randn(rows, HIDDEN, generator=gr) * 0.25).to(torch.bfloat16)
    return {
        k: v.cuda().contiguous()
        for k, v in dict(ids=ids, w=w, x=x, x_sf=x_sf, shared=shared).items()
    }


def _unfinalized(rows: int, seed: int):
    """This rank's routed experts before the top-k sum, as ``test_modeling_v2_latent_moe_tail._unfinalized``
    builds them (seeded per rank)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_tail_routed_output import (
        UnfinalizedRoutedOutput,
    )

    gen = torch.Generator(device="cuda").manual_seed(seed * 17 + RANK)
    local = torch.randint(1, 9, (rows,), generator=gen, device="cuda")
    perm_rows = int(local.sum())
    y = torch.randn(perm_rows + 16, LATENT, generator=gen, device="cuda").to(torch.bfloat16)
    order = torch.randperm(perm_rows, generator=gen, device="cuda").to(torch.int32)
    slots = torch.full((rows, TOP_K), -1, dtype=torch.int32, device="cuda")
    start = 0
    for t, n in enumerate(local.tolist()):
        owned = torch.randperm(TOP_K, generator=gen, device="cuda")[:n]
        slots[t, owned] = order[start : start + n]
        start += n
    weights = (torch.rand(rows, TOP_K, generator=gen, device="cuda") * 0.25).to(torch.bfloat16)
    return UnfinalizedRoutedOutput(y, weights, slots)


def _prerouted(ids: torch.Tensor):
    """Runner-sort tables in the layout of ``moe_front_runner_sort`` (``e2p, p2t, total, t2e, t2l, num_tiles``)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import k31_w4a8_route

    e2p, p2t, t2e, t2l, num_tiles = k31_w4a8_route.route_tables(ids, 0, LOCAL, max(8, ids.shape[0]))
    return (e2p, p2t, num_tiles, t2e, t2l, num_tiles)


class _Call:
    """One tail call of a sequence: its inputs, made outside any graph, and how it runs."""

    def __init__(self, tail, rows: int, seed: int, published: bool, prerouted: bool = False):
        self.tail, self.rows, self.published, self.prerouted = tail, rows, published, prerouted
        self.step = _step(rows, seed)
        self.routed = None if published else _unfinalized(rows, seed)
        self.tables = _prerouted(self.step["ids"]) if published and prerouted else None

    def _experts_args(self):
        s = self.step
        return (s["x"], s["x_sf"], s["ids"], s["w"], *_weights(), 0, LOCAL, self.tail)

    def run(self) -> torch.Tensor:
        rms, up = _norm_weights()
        routed = self.routed
        if self.published:
            tail_ops.k31_latent_moe_tail_push_shared(self.step["shared"], self.tail, published=True)
            routed = experts_op.k31_published_routed_experts(*self._experts_args(), self.tables)
        return tail_ops.k31_latent_moe_tail(routed, self.step["shared"], rms, up, self.tail)

    def reference(self) -> torch.Tensor:
        rms, up = _norm_weights()
        if self.published:
            mine = experts_op.k31_published_routed_experts.reference(*self._experts_args())
        else:
            mine = tail_ops._finalized(self.routed)
        return tail_ops.k31_latent_moe_tail.reference(
            _gather(mine), _gather(self.step["shared"]), rms, up, tail_ops.EPS
        )


def _tail(eps: float = 1e-5):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_tail_latent import (
        KimiK3LatentMoETail,
    )
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=WORLD, rank=RANK, gpus_per_node=GPUS_PER_NODE, tp_size=WORLD)
    assert mapping.is_multi_node(), "these cells certify a group that spans trays"
    return KimiK3LatentMoETail.get(
        mapping, hidden_size=HIDDEN, latent_size=LATENT, rms_eps=eps, wave=True
    )


def check_the_wave_is_built() -> None:
    """A ``wave=True`` tail at TP 8 on SM103 takes published steps of 1..8 rows, and not 9."""
    tail = _tail()
    assert all(tail.publish_dest(m) is not None for m in range(1, 9)), "the wave serves 1..8 rows"
    assert tail.publish_dest(9) is None, "9 rows keep the collective"
    assert experts_op.published_serves(tail, 6) and not experts_op.published_serves(tail, 9)


def check_certified_cells() -> None:
    """Every world-8 cell of the tail, its mailbox form and the publishing experts, against the references."""
    tail = _tail()
    # The publishing experts' cells always publish: their spec has no ``published`` key.
    cells = [
        (c, bool(c.spec.get("published")))
        for c in tail_ops.k31_latent_moe_tail.CELLS
        if c.spec["world"] == WORLD
    ]
    cells += [
        (c, True) for c in experts_op.k31_published_routed_experts.CELLS if c.spec["world"] == WORLD
    ]
    for i, (cell, published) in enumerate(cells):
        spec = cell.spec
        call = _Call(tail, spec["rows"], 100 + i, published, bool(spec.get("prerouted")))
        with (
            validating(tail_ops.k31_latent_moe_tail),
            validating(experts_op.k31_published_routed_experts),
        ):
            with validating(tail_ops.k31_latent_moe_tail_push_shared):
                out = call.run()
        _measure(cell.why, out, call.reference())
    for i, cell in enumerate(
        c for c in tail_ops.k31_latent_moe_tail_to_mailbox.CELLS if c.spec["world"] == WORLD
    ):
        call = _Call(tail, cell.spec["rows"], 200 + i, bool(cell.spec.get("published")))
        rms, up = _norm_weights()
        routed = call.routed
        if call.published:
            tail_ops.k31_latent_moe_tail_push_shared(call.step["shared"], tail, published=True)
            routed = experts_op.k31_published_routed_experts(*call._experts_args())
        result = tail_ops.k31_latent_moe_tail_to_mailbox(routed, call.step["shared"], rms, up, tail)
        out = tail_ops.k31_latent_moe_tail_copy_out(result, call.rows, tail)
        _measure(cell.why, out, call.reference())
    dist.barrier()


def check_slot_reuse_over_alternating_rows() -> None:
    """More calls than the tail has Lamport buffers, alternating row counts, folded and published, with 9 rows
    (the collective) between them: every call matches its reference."""
    tail = _tail()
    plan = [
        (1, False),
        (6, True),
        (8, False),
        (9, False),
        (6, False),
        (1, True),
        (8, True),
        (2, False),
        (6, True),
    ]
    for i, (rows, published) in enumerate(plan):
        call = _Call(tail, rows, 400 + i, published, prerouted=published and i % 2 == 0)
        _measure(
            f"sequence call {i}: {rows} rows{' published' if published else ''}",
            call.run(),
            call.reference(),
        )
    dist.barrier()


def check_cuda_graph_replay() -> None:
    """One captured step of a published 6-row call, a folded 1-row call and a published 8-row call, replayed
    with new inputs copied in place, matches the references on every replay."""
    tail = _tail()
    calls = [
        _Call(tail, 6, 500, True, prerouted=True),
        _Call(tail, 1, 501, False),
        _Call(tail, 8, 502, True),
    ]
    for c in calls:  # The eager launches that a capture needs.
        c.run()
    torch.cuda.synchronize()
    dist.barrier()
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        outs = [c.run() for c in calls]
    torch.cuda.current_stream().wait_stream(stream)
    for replay in range(4):
        for j, c in enumerate(calls):
            fresh = _Call(tail, c.rows, 600 + 10 * replay + j, c.published)
            for k in ("x", "x_sf", "ids", "w", "shared"):
                c.step[k].copy_(fresh.step[k])
            if c.tables is not None:
                for dst, src in zip(c.tables, _prerouted(c.step["ids"])):
                    dst.copy_(src)
            if c.routed is not None:
                rows, weights, _slots = c.routed
                g = torch.Generator(device="cuda").manual_seed(800 + 10 * replay + j + 1000 * RANK)
                rows.copy_(torch.randn(rows.shape, generator=g, device="cuda").to(torch.bfloat16))
                weights.copy_(
                    (torch.rand(weights.shape, generator=g, device="cuda") * 0.25).to(
                        torch.bfloat16
                    )
                )
        graph.replay()
        torch.cuda.synchronize()
        for j, c in enumerate(calls):
            _measure(f"graph replay {replay} call {j}", outs[j], c.reference())
    dist.barrier()


def check_a_rank_local_wave_failure_falls_back_on_every_rank() -> None:
    """When the one-kernel tail fails to build on one rank, no rank uses it, and the collective serves all
    rows."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_tail_wave

    real = moe_tail_wave.WaveTail

    def flaky(*args, **kwargs):
        if RANK == 1:
            raise RuntimeError("injected wave build failure on rank 1")
        return real(*args, **kwargs)

    with mock.patch.object(moe_tail_wave, "WaveTail", flaky):
        tail = _tail(eps=2e-5)  # A separate key, so a new instance.
    assert tail._wave is None and tail.publish_dest(6) is None, "the wave is off on every rank"
    assert not experts_op.published_serves(tail, 6)
    rms, up = _norm_weights()
    routed = _unfinalized(6, 700)
    shared = _step(6, 700)["shared"]
    out = tail_ops.k31_latent_moe_tail(routed, shared, rms, up, tail)
    ref = tail_ops.k31_latent_moe_tail.reference(
        _gather(tail_ops._finalized(routed)), _gather(shared), rms, up, 2e-5
    )
    _measure("wave off after a failure on rank 1: 6 rows", out, ref)
    dist.barrier()


CHECKS = (
    check_the_wave_is_built,
    check_certified_cells,
    check_slot_reuse_over_alternating_rows,
    check_cuda_graph_replay,
    check_a_rank_local_wave_failure_falls_back_on_every_rank,
)


def _run_one_rank(device: int) -> int:
    """Body of one srun task. ``device`` is the node-local index the srun step gave this task."""
    global RANK, WORLD, tail_ops, experts_op, bf16_deviation, validating
    RANK, WORLD = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert WORLD == 8, "the one-kernel tail is built for 8 ranks"
    torch.cuda.set_device(device)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo", init_method="env://", device_id=torch.device("cuda", device)
    )
    from _k31_utils import bf16_deviation as _deviation
    from _validating import validating as _validating

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe import latent_moe_tail as _tail_ops
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe import (
        published_routed_experts as _experts,
    )

    tail_ops, experts_op, bf16_deviation, validating = _tail_ops, _experts, _deviation, _validating
    for check in CHECKS:
        try:
            with torch.inference_mode():
                check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
        if RANK == 0:
            print(f"[rank 0] passed {check.__name__}", flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    if "--srun" in sys.argv:
        sys.exit(_run_one_rank(device=_rank_job.adopt_srun_env()))
    # CI (``test_e2e.py::test_k31_latent_moe_tail_wave``) sets RANK, WORLD_SIZE, LOCAL_RANK and the rendezvous.
    assert "RANK" in os.environ, "run one rank per srun task: see the module docstring"
    sys.exit(_run_one_rank(device=int(os.environ["LOCAL_RANK"])))
