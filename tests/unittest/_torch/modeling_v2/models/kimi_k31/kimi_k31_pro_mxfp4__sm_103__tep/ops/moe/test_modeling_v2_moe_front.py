# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 moe_front entry on one GB300 tray (four MPI ranks).

Each cell (a sample of the entry's, ``sample_cells``) runs on four ranks: every rank builds the same unsharded
weights from the cell's seed, packs its slice (``front_weight``), calls the entry on the shared input through the TP
group's workspace and gates the result against the entry's reference (the replicated router GEMM + latent_down +
``kimi_k3_noaux_tc_mxfp8_quant`` [+ the shared gate_up + SiTU]). The top-16 sets must match, the weights agree where
the order does, at most 1% of the MXFP8 bytes / scales may differ (the latent's last bit), the SiTU within BF16-level
error.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

import sys
import types
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.ops.moe.moe_front import (  # noqa: E501
    HIDDEN,
    NUM_EXPERTS,
    moe_front,
)

__extra_import_path__ = ["../../../../..", "../../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
    sample_cells,
)
from _validating import validating  # noqa: E402 — needs the path declared above

pickle_by_value(__name__)

WORLD = 4
#: The routed latent width (Kimi K3.1).
LATENT = 3584
GATE_CAP, LINEAR_CAP = 4.0, 25.0
pytestmark = on_ranks(WORLD, 103)


def _weights(seed: int, world: int, shared_cols: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    down = (torch.randn(LATENT, HIDDEN, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    router = (torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02).to(
        torch.bfloat16
    )
    bias = (torch.rand(NUM_EXPERTS, device="cuda", generator=gen) - 0.5) * 0.19
    shards = None
    if shared_cols:
        shards = [
            (torch.randn(2 * shared_cols, HIDDEN, device="cuda", generator=gen) * 0.02).to(
                torch.bfloat16
            )
            for _ in range(world)
        ]
    return down, router, bias, shards


def _rank_cell(spec: dict, seed: int) -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.ops.moe import (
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
    same = ids == r_ids
    weight_bad = int(((weights.float() - r_weights.float()).abs() > 1e-2)[same].sum())
    soft = int((codes.view(torch.uint8) != r_codes.view(torch.uint8)).sum())
    soft += int((scales.reshape(-1) != r_scales.reshape(-1)).sum())
    situ_err = 0.0
    if shared_cols:
        situ_err = (shared.float() - r_shared.float()).abs().max().item() / max(
            r_shared.float().abs().max().item(), 1e-6
        )
    return dict(
        rank=rank,
        set_diff=set_diff,
        weight_bad=weight_bad,
        soft=soft,
        elems=codes.numel(),
        situ_err=situ_err,
        shapes=(tuple(ids.shape), tuple(weights.shape), tuple(codes.shape), tuple(scales.shape)),
    )


CELLS = sample_cells(moe_front.CELLS, size_key="rows")[:2]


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
        assert r["soft"] <= r["elems"] // 100, r
        assert r["situ_err"] <= 2e-2, r


def _rank_runner_sort(rows: int, tile: int, seed: int) -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as kernel_mod
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.ops.moe import (
        moe_front as op_mod,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    registry = vars(
        sys.modules.setdefault("_k31_front_ws", types.ModuleType("_k31_front_ws"))
    ).setdefault("by_world", {})
    if WORLD not in registry:
        mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=rank, gpus_per_node=WORLD)
        registry[WORLD] = op_mod.front_workspace(mapping)
    ws = registry[WORLD]
    down, router, bias, _ = _weights(seed, WORLD, 0)
    weight = op_mod.front_weight(down, router, rank, WORLD, None)
    gen = torch.Generator(device="cuda").manual_seed(seed + 7)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)

    ids, _, _, _, _, prerouted = kernel_mod.run_moe_front(
        x,
        weight,
        bias,
        1.0,
        ws,
        shared_cols=0,
        gate_cap=GATE_CAP,
        linear_cap=LINEAR_CAP,
        sort=(tile, 0, NUM_EXPERTS, NUM_EXPERTS),
    )
    torch.cuda.synchronize()
    e2p, p2t, total, tile_expert, tile_limit, num_tiles = prerouted
    ids_cpu = ids.cpu().tolist()
    e2p_cpu = e2p.cpu().tolist()
    p2t_cpu = p2t.cpu().tolist()
    total_val = int(total.item())
    ntiles = int(num_tiles.item())
    te_cpu = tile_expert[:ntiles].cpu().tolist()
    tl_cpu = tile_limit[:ntiles].cpu().tolist()

    # Build independent reference from the returned top-16 IDs (single-tile: rows <= tile).
    by_expert: dict[int, list[int]] = {}
    for tok, row_ids in enumerate(ids_cpu):
        for eid in row_ids:
            by_expert.setdefault(eid, []).append(tok)
    active_experts = sorted(by_expert)
    exp_ntiles = len(active_experts)
    exp_total = exp_ntiles * tile
    exp_te = active_experts
    exp_tl = [ti * tile + len(by_expert[eid]) for ti, eid in enumerate(active_experts)]
    exp_e2p = []
    exp_p2t_live = {}
    tile_of = {eid: ti for ti, eid in enumerate(active_experts)}
    seen_pos: dict[int, int] = {}
    for tok, row_ids in enumerate(ids_cpu):
        for eid in row_ids:
            pos = seen_pos.get(eid, 0)
            seen_pos[eid] = pos + 1
            perm = tile_of[eid] * tile + pos
            exp_e2p.append(perm)
            exp_p2t_live[perm] = tok

    return dict(
        rank=rank,
        ntiles_ok=(ntiles == exp_ntiles),
        total_ok=(total_val == exp_total),
        te_ok=(te_cpu == exp_te),
        tl_ok=(tl_cpu == exp_tl),
        e2p_ok=(e2p_cpu == exp_e2p),
        p2t_ok=all(p2t_cpu[p] == t for p, t in exp_p2t_live.items()),
    )


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(("rows", "tile"), [(7, 8), (15, 16)], ids=["m7-tile8", "m15-tile16"])
def test_moe_front_single_tile_warp_sort_partial_warps(mpi_pool_executor, rows, tile) -> None:
    """Exercise single-tile in-warp bitmap prefix sort across both sorting-warp counts (4 & 7)
    with odd row counts producing partial final warps (e < n_e)."""
    results = run_per_rank(
        mpi_pool_executor, _rank_runner_sort, rows, tile, 17818 + rows, world=WORLD
    )
    for r in results:
        assert r["ntiles_ok"] and r["total_ok"] and r["te_ok"] and r["tl_ok"], r
        assert r["e2p_ok"] and r["p2t_ok"], r
