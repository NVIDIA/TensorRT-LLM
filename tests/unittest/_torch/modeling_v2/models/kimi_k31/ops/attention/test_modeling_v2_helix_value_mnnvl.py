# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 Helix value exchange (``ops/attention/helix_value``) on real peers: four MPI ranks
of one sm_103 tray, a Helix CP 4 group over its MNNVL workspace.

Every rank creates the group's workspace (collective), regenerates every rank's padded attention outputs from one
seed and runs whole steps of exchanges back to back through the entry, with no synchronization between them: eagerly,
and captured in a CUDA graph and replayed on refilled inputs between eager steps. Its values must be the entry's
reference over all four ranks up to the order of the FP32 sums, the gated output bit for bit the output gate op on
the ungated one, and its receive buffer re-armed.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the Helix value exchange is a CuTe DSL kernel", allow_module_level=True)

__extra_import_path__ = ["../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
)

pickle_by_value(__name__)

WORLD = 4
HEADS, PADDED, LATENT, VALUE = 32, 64, 512, 128
LAYERS = 5  # an odd count: the step boundary repeats no slot either
STEPS = 3
#: The rows up to which the group's workspace is asked to serve a step.
ROW_LIMIT = 24

pytestmark = on_ranks(WORLD, 103, cutedsl=True)


def _inputs(rows: int, seed: int):
    """The group's attention outputs of one exchange in rank order, the same on every rank that derives them:
    padded partials and statistics with NaN in the padding heads, NaN partials with finite statistics in the rows a
    rank holds no key for, the mask of those rows, the V weight of every head and the gate logits of every rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    owned = HEADS // WORLD
    partials = torch.randn(WORLD, rows, PADDED, LATENT, device="cuda", generator=gen).bfloat16()
    stats = torch.empty(WORLD, rows, PADDED, 2, device="cuda")
    stats[..., 0] = torch.randn(WORLD, rows, PADDED, device="cuda", generator=gen) * 4.0
    stats[..., 1] = torch.rand(WORLD, rows, PADDED, device="cuda", generator=gen) * 29.5 + 0.5
    noop = torch.rand(WORLD, rows, device="cuda", generator=gen) < 0.3
    if seed % 2:
        noop[:, 0] = True  # a row no rank holds a key for
    partials[noop] = float("nan")
    partials[:, :, HEADS:] = float("nan")
    stats[:, :, HEADS:] = float("nan")
    v_full = torch.randn(HEADS, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5
    gates = torch.empty(WORLD, rows, owned * VALUE, device="cuda").uniform_(-6, 6, generator=gen)
    return partials, stats, noop, v_full.bfloat16(), gates.bfloat16()


def _rank_exchange(row_counts: tuple, dedicated_pushers: bool, seed: int) -> dict:
    """One rank's half of the case; runs inside an MPI pool worker. Every check comes after the rank's launches of
    a round, so a failed check leaves no peer waiting for this rank's rows."""
    from mpi4py import MPI

    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import helix_value as hv
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.sigmoid_gate_mul import (
        k31_sigmoid_gate_mul,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix_value import (
        helix_value_exchange,
        helix_value_rows,
        helix_value_workspace,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    owned = HEADS // WORLD
    mine = slice(rank * owned, (rank + 1) * owned)
    # A model's layers share its Helix mapping, and with it the group's workspace.
    mapping = Mapping(
        world_size=WORLD,
        rank=rank,
        cp_size=WORLD,
        tp_size=1,
        cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
        gpus_per_node=WORLD,
    )
    problems = []
    limit = helix_value_rows(mapping, HEADS, ROW_LIMIT)
    workspace = helix_value_workspace(mapping, HEADS, limit, dedicated_pushers)
    if limit != ROW_LIMIT or workspace is None:
        return dict(rank=rank, problems=[f"no workspace (row limit {limit})"])
    if helix_value_workspace(mapping, HEADS, limit, dedicated_pushers) is not workspace:
        problems.append("a second workspace for the same model")
    if workspace.dedicated_pushers is not dedicated_pushers:
        problems.append("the workspace's roles")

    def launch(case, use_gate, slot):
        partials, stats, noop, v_full, gates = case
        rows = partials.shape[1]
        return helix_value_exchange(
            workspace,
            partials[rank].view(rows, -1)[:, : HEADS * LATENT],
            stats[rank][:, :HEADS],
            noop[rank],
            gates[rank] if use_gate else None,
            v_full[mine],
            slot,
        )

    def check(out, case, use_gate, where):
        partials, stats, noop, v_full, gates = case
        gate = gates[rank] if use_gate else None
        expect = helix_value_exchange.reference(
            partials[:, :, :HEADS], stats[:, :, :HEADS], noop, gate, v_full[mine], rank
        ).double()
        got = out.double()
        if not bool(torch.isfinite(got).all()):
            problems.append(f"{where}: not finite")
        elif float((got - expect).norm()) > 0.02 * float(expect.norm()) + 1e-6:
            problems.append(f"{where}: off the reference")

    with torch.inference_mode():
        for rows in row_counts:
            cases = [
                _inputs(rows, seed + 1000 * rows + 10 * step + layer)
                for step in range(STEPS)
                for layer in range(LAYERS)
            ]
            plain = None
            for use_gate in (False, True):
                # Whole steps back to back, with no synchronization between the exchanges.
                outs = [
                    launch(case, use_gate, hv.layer_slot(i % LAYERS))
                    for i, case in enumerate(cases)
                ]
                torch.cuda.synchronize()
                for i, (out, case) in enumerate(zip(outs, cases)):
                    check(out, case, use_gate, f"rows {rows} gate {use_gate} exchange {i}")
                    if use_gate and not torch.equal(
                        out.view(torch.int16),
                        k31_sigmoid_gate_mul(plain[i], case[4][rank]).view(torch.int16),
                    ):
                        # The epilogue is the output gate op's arithmetic on the rounded projection.
                        problems.append(f"rows {rows} exchange {i}: gate epilogue bits")
                plain = outs
            # Between two barriers no rank launches: every rank has merged what it received, and no peer has
            # started the next round's pushes into this rank's buffer.
            MPI.COMM_WORLD.Barrier()
            if not workspace.armed():
                problems.append(f"rows {rows}: receive buffer not re-armed")
            MPI.COMM_WORLD.Barrier()

        # One step in a CUDA graph: its launches keep their slots, and its replays read the refilled inputs.
        rows = row_counts[0]
        held = [_inputs(rows, seed + 7000 + layer) for layer in range(LAYERS)]

        def refill(step):
            for layer, case in enumerate(held):
                for dst, src in zip(case, _inputs(rows, seed + 7000 + 10 * step + layer)):
                    dst.copy_(src)

        def step():
            return [launch(case, True, hv.layer_slot(layer)) for layer, case in enumerate(held)]

        def check_step(outs, what):
            torch.cuda.synchronize()
            for layer, (out, case) in enumerate(zip(outs, held)):
                check(out, case, True, f"{what} layer {layer}")

        check_step(step(), "eager step")
        refill(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step()
        for it in range(2):
            refill(2 + 2 * it)
            graph.replay()
            check_step(captured, f"replay {it}")
            refill(3 + 2 * it)
            check_step(step(), f"eager step after replay {it}")
        if not workspace.armed():
            problems.append("receive buffer not re-armed after the graph steps")
    return dict(rank=rank, problems=problems)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("dedicated_pushers", [False, True], ids=["default_roles", "dedicated"])
def test_exchange_on_real_peers(mpi_pool_executor, dedicated_pushers):
    # A decode step's rows at one request, one 16-row tile exactly, and a second tile.
    results = run_per_rank(
        mpi_pool_executor, _rank_exchange, (6, 16, 17), dedicated_pushers, 20, world=WORLD
    )
    assert not any(r["problems"] for r in results), results
