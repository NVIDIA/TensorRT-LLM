# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the helix8 target's moe_front entries on one GB300 tray (four MPI ranks).

Each cell of the entry (all of its ``CELLS``) runs on four ranks: every rank builds the same unsharded
weights from the cell's seed, packs its slice (``front_weight``), calls the entry on the shared input through the TP
group's workspace and gates the result against the entry's reference (the replicated router GEMM + latent_down +
``kimi_k3_noaux_tc_mxfp8_quant`` [+ the shared gate_up + SiTU]) -- in plain PyTorch. The top-16 sets must match,
the routing weights agree expert by expert (aligned by expert id, whatever the order), the dequantized MXFP8 latent
agrees with the reference's within one E4M3 step of each element (a byte may differ where the BF16 latent rounds
the other way, and a group's scale may then differ by a power of two), the SiTU within BF16-level error.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

import sys
import types
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8.ops.moe.moe_front import (  # noqa: E501
    HIDDEN,
    NUM_EXPERTS,
    moe_front,
    moe_front_runner_sort,
    sort_reference,
)

__extra_import_path__ = ["../../../../..", "../../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
)
from _validating import validating  # noqa: E402 — needs the path declared above

pickle_by_value(__name__)

WORLD = 4
#: The routed latent width (Kimi K3.1).
LATENT = 3584
GATE_CAP, LINEAR_CAP = 4.0, 25.0
pytestmark = on_ranks(WORLD, 103, cutedsl=True)


def _weights(seed: int, world: int, shared_cols: int, hot: int | None = None):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    down = (torch.randn(LATENT, HIDDEN, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    router = (torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02).to(
        torch.bfloat16
    )
    bias = (torch.rand(NUM_EXPERTS, device="cuda", generator=gen) - 0.5) * 0.19
    if hot is not None:
        # One expert wins the top-16 of every token, whatever the input: it gets one row per token.
        bias[hot] += 10.0
    shards = None
    if shared_cols:
        shards = [
            (torch.randn(2 * shared_cols, HIDDEN, device="cuda", generator=gen) * 0.02).to(
                torch.bfloat16
            )
            for _ in range(world)
        ]
    return down, router, bias, shards


def _weight_mismatches(ids, weights, r_ids, r_weights) -> int:
    """The routing weights that differ by more than 1e-2, matched by expert id: the kernel's top-16 order may differ
    from the reference's, so both rows are put in expert order first (the expert sets are gated separately)."""
    order, r_order = ids.long().argsort(dim=1), r_ids.long().argsort(dim=1)
    got, want = weights.float().gather(1, order), r_weights.float().gather(1, r_order)
    return int(((got - want).abs() > 1e-2).sum())


def _dequant_mismatches(codes, scales, r_codes, r_scales) -> int:
    """The elements of the dequantized MXFP8 latent that differ from the reference's by more than one E4M3 step.

    Both sides are dequantized (element * 2^(scale - 127)). One step is 2^-3 of the reference value, and at least
    2^-9 of the larger group scale (the step of the smallest E4M3 subnormals). A byte that differs where the BF16
    latent rounds the other way moves a value by at most this; any larger difference is a wrong value."""
    rows = codes.shape[0]
    groups = LATENT // 32

    def dequant(c, sf):
        scale = torch.exp2(sf.reshape(rows, groups).float() - 127).unsqueeze(-1)
        return c.reshape(rows, groups, 32).float() * scale, scale

    got, got_scale = dequant(codes, scales)
    want, want_scale = dequant(r_codes, r_scales)
    tolerance = want.abs() * 2**-3 + torch.maximum(got_scale, want_scale) * 2**-9
    return int(((got - want).abs() > tolerance).sum())


def _rank_cell(spec: dict, seed: int) -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8.ops.moe import (
        moe_front as op_mod,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    world, rows, shared_cols = spec["world"], spec["rows"], spec["shared_cols"]
    registry = vars(
        sys.modules.setdefault("_k31_front_ws", types.ModuleType("_k31_front_ws"))
    ).setdefault("by_world", {})
    if world not in registry:
        mapping = Mapping(world_size=world, tp_size=world, rank=rank, gpus_per_node=world)
        registry[world] = op_mod.front_workspace(mapping)
    ws = registry[world]
    down, router, bias, shards = _weights(seed, world, shared_cols)
    shard = shards[rank] if shards else None
    weight = op_mod.front_weight(down, router, rank, world, shard)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    args = (x, weight, bias, spec["scale"], ws, shared_cols, GATE_CAP, LINEAR_CAP)
    with validating(moe_front):
        got = moe_front(*args)
    ref = moe_front.reference(x, down, router, bias, spec["scale"], shard, GATE_CAP, LINEAR_CAP)
    torch.cuda.synchronize()
    ids, weights, codes, scales, shared = got
    r_ids, r_weights, r_codes, r_scales, r_shared = ref
    set_diff = sum(len(set(ids[t].tolist()) ^ set(r_ids[t].tolist())) for t in range(rows))
    weight_bad = _weight_mismatches(ids, weights, r_ids, r_weights)
    code_bad = int((codes.view(torch.uint8) != r_codes.view(torch.uint8)).sum())
    scale_bad = int((scales.reshape(-1) != r_scales.reshape(-1)).sum())
    value_bad = _dequant_mismatches(codes, scales, r_codes, r_scales)
    situ_err = 0.0
    if shared_cols:
        situ_err = (shared.float() - r_shared.float()).abs().max().item() / max(
            r_shared.float().abs().max().item(), 1e-6
        )
    return dict(
        rank=rank,
        set_diff=set_diff,
        weight_bad=weight_bad,
        code_bad=code_bad,
        code_elems=codes.numel(),
        scale_bad=scale_bad,
        scale_elems=scales.numel(),
        value_bad=value_bad,
        situ_err=situ_err,
        shapes=(tuple(ids.shape), tuple(weights.shape), tuple(codes.shape), tuple(scales.shape)),
    )


CELLS = tuple(moe_front.CELLS)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:48] for c in CELLS])
def test_certified_cells(cell, mpi_pool_executor) -> None:
    spec = cell.spec
    assert spec["world"] == WORLD
    seed = zlib.crc32(cell.why.encode()) % 2**31
    results = run_per_rank(mpi_pool_executor, _rank_cell, spec, seed, world=WORLD)
    rows = spec["rows"]
    for r in results:
        assert r["shapes"] == ((rows, 16), (rows, 16), (rows, LATENT), (rows, LATENT // 32)), r
        assert r["set_diff"] == 0 and r["weight_bad"] == 0, r
        assert r["value_bad"] == 0, r
        assert r["situ_err"] <= 2e-2, r


def _rank_sort_cell(spec: dict, seed: int) -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8.ops.moe import (
        moe_front as op_mod,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    world, rows, tile = spec["world"], spec["rows"], spec["tile"]
    offset, local = spec["offset"], spec["local"]
    registry = vars(
        sys.modules.setdefault("_k31_front_ws", types.ModuleType("_k31_front_ws"))
    ).setdefault("by_world", {})
    if world not in registry:
        mapping = Mapping(world_size=world, tp_size=world, rank=rank, gpus_per_node=world)
        registry[world] = op_mod.front_workspace(mapping)
    ws = registry[world]
    down, router, bias, _ = _weights(seed, world, 0, spec.get("hot"))
    weight = op_mod.front_weight(down, router, rank, world, None)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    args = (x, weight, bias, spec["scale"], ws, 0, GATE_CAP, LINEAR_CAP, tile, offset, local)
    with validating(moe_front_runner_sort):
        got = moe_front_runner_sort(*args)
    ref = moe_front_runner_sort.reference(
        x, down, router, bias, spec["scale"], None, GATE_CAP, LINEAR_CAP, tile, offset, local
    )
    torch.cuda.synchronize()
    ids, weights, codes, scales, _, prerouted = got
    r_ids, r_weights, r_codes, r_scales, _, r_prerouted = ref
    assert r_prerouted is None
    set_diff = sum(len(set(ids[t].tolist()) ^ set(r_ids[t].tolist())) for t in range(rows))
    weight_bad = _weight_mismatches(ids, weights, r_ids, r_weights)
    code_bad = int((codes.view(torch.uint8) != r_codes.view(torch.uint8)).sum())
    scale_bad = int((scales.reshape(-1) != r_scales.reshape(-1)).sum())
    value_bad = _dequant_mismatches(codes, scales, r_codes, r_scales)
    # The runner's tables of the call's own ids, in plain PyTorch.
    e2p, p2t, total, t2e, t2l, nt = sort_reference(ids, offset, local, tile)
    g_e2p, g_p2t, g_total, g_t2e, g_t2l, g_nt = prerouted
    tables = dict(
        num_tiles=int(g_nt[0]) == nt,
        total=int(g_total[0]) == total,
        expanded_to_permuted=bool(torch.equal(g_e2p, e2p)),
        # The fused front leaves a tile's padding slots unwritten (the consumer masks them with the tile limit), so
        # only the slots that hold a row are compared.
        permuted_to_token=bool(torch.equal(g_p2t[:total][p2t >= 0], p2t[p2t >= 0])),
        tile_expert=bool(torch.equal(g_t2e[:nt], t2e)),
        tile_limit=bool(torch.equal(g_t2l[:nt], t2l)),
    )
    # The mapping from routed rows to local expert slots, from the tables alone: a row of a local expert sits in a
    # tile of that expert (offset by the rank's first local expert) and names its token; the others are unrouted.
    flat = ids.reshape(-1).long()
    is_local = (flat >= offset) & (flat < offset + local)
    permuted = g_e2p.long()
    routed = permuted >= 0
    mapping_ok = bool(torch.equal(routed, is_local))
    if routed.any():
        slots = permuted[routed]
        mapping_ok &= bool(torch.equal(g_t2e.long()[slots // tile] + offset, flat[routed]))
        mapping_ok &= bool(torch.equal(g_p2t.long()[slots], torch.nonzero(routed).flatten() // 16))
    return dict(
        rank=rank,
        set_diff=set_diff,
        weight_bad=weight_bad,
        code_bad=code_bad,
        code_elems=codes.numel(),
        scale_bad=scale_bad,
        scale_elems=scales.numel(),
        value_bad=value_bad,
        tables=tables,
        mapping_ok=mapping_ok,
        local_rows=int(is_local.sum()),
    )


SORT_CELLS = tuple(moe_front_runner_sort.CELLS)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("cell", SORT_CELLS, ids=[c.why[:48] for c in SORT_CELLS])
def test_runner_sort_cells(cell, mpi_pool_executor) -> None:
    """Every cell through the entry and the references: the five front outputs against the plain-PyTorch
    reference, and the runner's tables against ``sort_reference`` on the call's ids, at each cell's local expert
    range (nonzero offsets included)."""
    spec = cell.spec
    assert spec["world"] == WORLD
    seed = zlib.crc32(cell.why.encode()) % 2**31
    results = run_per_rank(mpi_pool_executor, _rank_sort_cell, spec, seed, world=WORLD)
    for r in results:
        assert r["set_diff"] == 0 and r["weight_bad"] == 0, r
        assert r["value_bad"] == 0, r
        assert all(r["tables"].values()), r
        assert r["mapping_ok"], r
