# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 sharded MoE head on one GB300 tray (four MPI ranks).

Every rank builds the engine `AllReduce` module of the TP group (bf16, MNNVL forced: one tray), whose workspace the
head's gather uses, regenerates the cell's inputs and runs the sharded head on its slice of the head weight: the
gathered router logits and routed latent must agree numerically with the replicated head's (``reference``) for
random inputs at two scales, repeated tokens, large spikes and all-zero rows. Cross-rank agreement is bitwise,
including exact-cancellation inputs, which are not compared with a different accumulation order in cuBLAS.
The routed variant (the MoE prologue folded into the all-gather) must give the bits of the sharded head followed
by the MoE prologue with the runner's weights, for three correction biases (with the zero bias every score of an
all-zero row ties, so routing takes its exact top-k fallback).

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the sharded head is CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.moe_head_shard import (  # noqa: E402, E501
    gather_bytes,
    k31_moe_head_shard,
    k31_moe_head_shard_routed,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
    sample_cells,
    tray_allreduce,
)
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

pickle_by_value(__name__)

WORLD = 4
HIDDEN, ROUTER, LATENT = 7168, 896, 3584
pytestmark = on_ranks(WORLD, 103)


def _battery(rows: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor, bool]]:
    """Inputs, head weights and whether a cuBLAS comparison is appropriate; identical on every rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = (torch.randn(ROUTER + LATENT, HIDDEN, generator=gen, device="cuda") * 0.02).to(
        torch.bfloat16
    )
    cancel = weight.clone()
    cancel[:, HIDDEN // 2 :] = -cancel[:, : HIDDEN // 2]
    pairs = [
        (
            (torch.randn(rows, HIDDEN, generator=gen, device="cuda") * s).to(torch.bfloat16),
            weight,
            True,
        )
        for s in (0.5, 4.0)
    ]
    one = (torch.randn(1, HIDDEN, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    pairs.append((one.repeat(rows, 1), weight, True))
    spikes = torch.randn(rows, HIDDEN, generator=gen, device="cuda") * 0.01
    spikes[:, ::97] = 30.0
    pairs.append((spikes.to(torch.bfloat16), weight, True))
    for _ in range(2):
        x = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
        x[:, HIDDEN // 2 :] = x[:, : HIDDEN // 2]
        pairs.append((x, cancel, False))
    pairs.append((torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda"), weight, True))
    return pairs


def _rank_workspace(spec: dict):
    """This rank's index and the head's gather workspace on the TP group's engine all-reduce, for the cell's rows."""
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.oproj_allreduce_push import (  # noqa: E501
        lamport_workspace,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    _, ar = tray_allreduce(rank, WORLD, gpus_per_node=4)
    width = 2 * gather_bytes(1, WORLD) // (4 * WORLD)
    return rank, lamport_workspace(ar, spec["rows"], width, one_shot=True)


def _same(a, b) -> bool:
    return all(
        bool(torch.equal(u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8)))
        for u, v in zip(a, b)
    )


def _same_on_ranks(outputs: tuple[torch.Tensor, ...]) -> bool:
    """Compare each output's bytes with rank zero without relying on a numerical reference."""
    from mpi4py import MPI

    equal = True
    for output in outputs:
        actual = output.contiguous().view(torch.uint8).cpu()
        expected = actual.numpy().copy()
        MPI.COMM_WORLD.Bcast(expected, root=0)
        equal &= bool(torch.equal(actual, torch.from_numpy(expected)))
    return equal


def _rank_cell(spec: dict, seed: int) -> dict:
    """Complete the cross-rank collectives before assertions against the numerical reference."""
    rank, ws = _rank_workspace(spec)
    equal = True
    comparisons = []
    with torch.inference_mode():
        for x, weight, compare_reference in _battery(spec["rows"], seed):
            with validating(k31_moe_head_shard):
                out = k31_moe_head_shard(x, weight, rank, WORLD, ws)
            equal &= _same_on_ranks(out)
            if compare_reference:
                ref = k31_moe_head_shard.reference(x, weight, rank, WORLD, None)
                comparisons.append((out, ref))
        for out, ref in comparisons:
            assert_within_ulp(out[0], ref[0], element_ulp=256.0, rms_ulp=128.0)
            assert_within_ulp(out[1], ref[1], element_ulp=2.0, rms_ulp=0.5)
    return dict(rank=rank, equal=equal)


CELLS = sample_cells(
    tuple(c for c in k31_moe_head_shard.CELLS if c.spec["rows"] <= 176), size_key="rows"
)[:2]


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[30:70] for c in CELLS])
def test_certified_cells(cell, mpi_pool_executor) -> None:
    seed = zlib.crc32(cell.why.encode()) % 2**31
    for r in run_per_rank(mpi_pool_executor, _rank_cell, cell.spec, seed, world=WORLD):
        assert r["equal"], r


def _rank_cell_routed(spec: dict, seed: int) -> dict:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_prologue import (
        k31_moe_prologue,
    )

    rank, ws = _rank_workspace(spec)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    biases = [torch.zeros(ROUTER, device="cuda")] + [
        torch.randn(ROUTER, generator=gen, device="cuda") * s for s in (0.05, 2.0)
    ]
    equal = True
    with torch.inference_mode():
        for x, weight, _compare_reference in _battery(spec["rows"], seed):
            for bias in biases:
                logits, latent = k31_moe_head_shard(x, weight, rank, WORLD, ws)
                unfused = k31_moe_prologue(logits, bias, 1.0, latent, True)
                with validating(k31_moe_head_shard_routed):
                    out = k31_moe_head_shard_routed(x, weight, bias, rank, WORLD, ws)
                equal &= _same(out, unfused)
                equal &= _same_on_ranks(out)
    return dict(rank=rank, equal=equal)


ROUTED_CELLS = CELLS


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(
    "cell",
    ROUTED_CELLS,
    ids=[c.why[30:70] for c in ROUTED_CELLS],
)
def test_routed_cells(cell, mpi_pool_executor) -> None:
    seed = zlib.crc32(cell.why.encode()) % 2**31
    for r in run_per_rank(mpi_pool_executor, _rank_cell_routed, cell.spec, seed, world=WORLD):
        assert r["equal"], r


def _rank_tp32_wide() -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import (
        LamportWorkspace,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_prologue import (
        k31_moe_prologue,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping, _ = tray_allreduce(rank, WORLD, gpus_per_node=WORLD)
    comm = _get_mnnvl_workspace_comm(mapping)
    capacity = gather_bytes(384, 32)
    handle = _make_mnnvl_mcast_buffer(comm, 3 * capacity, mapping, mapping.is_multi_node())
    local = handle.get_uc_buffer(rank, (3 * capacity // 4,), torch.int32, 0)
    local.fill_(-(2**31))
    workspace = LamportWorkspace(
        world=32,
        rank=rank,
        uc_local=local.data_ptr(),
        mc_base=handle.get_mc_buffer((1,), torch.int32, 0).data_ptr(),
        peer_ptrs=torch.empty(0, device="cuda", dtype=torch.int64),
        flags=torch.tensor([0, 2, capacity, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device="cuda"),
        bytes_per_buffer=capacity,
    )
    gen = torch.Generator(device="cuda").manual_seed(1859)
    weight = torch.randn(
        ROUTER + LATENT, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=gen
    )
    bias = torch.randn(ROUTER, generator=gen, device="cuda") * 0.05
    equal = True
    with torch.inference_mode():
        for rows in (177, 228, 384, 241):
            x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=gen)
            logits, latent = k31_moe_head_shard.reference(x, weight, rank, 32, workspace)
            expected = k31_moe_prologue(logits, bias, 1.0, latent, True)
            # The four physical peers multicast the first four TP32 slices. Supply the remaining
            # slices from the replicated reference before each call, including after buffer rotation.
            current = workspace.flags[0].item()
            buf = local.narrow(0, current * capacity // 4, gather_bytes(rows, 32) // 4)
            slots = buf.view(rows, 32, -1)
            slots[:, WORLD:, :28].copy_(logits.reshape(rows, 32, 28)[:, WORLD:].view(torch.int32))
            slots[:, WORLD:, 28:].copy_(latent.reshape(rows, 32, 112)[:, WORLD:].view(torch.int32))
            torch.cuda.synchronize()
            comm.Barrier()
            with validating(k31_moe_head_shard_routed):
                out = k31_moe_head_shard_routed(x, weight, bias, rank, 32, workspace)
            equal &= _same(out, expected)
            torch.cuda.synchronize()
            comm.Barrier()
    return dict(rank=rank, equal=equal)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_tp32_wide_routed_head(mpi_pool_executor) -> None:
    results = run_per_rank(mpi_pool_executor, _rank_tp32_wide, world=WORLD)
    assert all(result["equal"] for result in results), results
